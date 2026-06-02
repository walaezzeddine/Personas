

import os
import time
import asyncio
import json
import base64
import re
import unicodedata
from typing import Dict, List, Optional, Any
from urllib.parse import urlparse
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from ..prompts.builder import build_system_prompt
from ..prompts.execution_prompt import build_execution_prompt
from ..tools.parser import parse_response
from ..tools.dom_extractor import SnapshotCompressor
from ..utils.config import Config
from ..strategies import get_strategy
from ..observability import (
    langfuse_observation,
    langfuse_update_observation,
    record_generation_usage,
)

# ── Extracted sub-modules ────────────────────────────────────────────
from .dom_parser import DOMParser
from .action_executor import ActionExecutor
from .trace_formatter import TraceFormatter

# Optional MCP dependencies — imported lazily so the existing pipeline keeps
# working even when langchain-mcp-adapters is not installed.
try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False

# BROWSER USE INTEGRATION — START
try:
    from browser_use import Browser
    from browser_use.browser.config import BrowserConfig
    BROWSER_USE_AVAILABLE = True
except ImportError:
    BROWSER_USE_AVAILABLE = False
    # Fallback for newer browser-use versions where BrowserConfig moved.
    try:
        from browser_use import Browser, BrowserProfile as BrowserConfig
        BROWSER_USE_AVAILABLE = True
    except ImportError:
        pass
# BROWSER USE INTEGRATION — END

# GEMINI VISION — START
# To use Google Gemini vision: pip install langchain-google-genai
# Then set GOOGLE_API_KEY=AIza... in .env
# Get free API key at: https://aistudio.google.com/app/apikey
# GEMINI VISION — END


def _redact_observability_payload(value: Any) -> Any:
    """Redact obvious secrets before sending payloads to observability tools."""
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            key_text = str(key).lower()
            if any(secret_key in key_text for secret_key in ("password", "token", "secret", "api_key")):
                redacted[key] = "<redacted>"
            else:
                redacted[key] = _redact_observability_payload(item)
        return redacted
    if isinstance(value, list):
        return [_redact_observability_payload(item) for item in value]
    return value


def _short_observability_text(text: Any, limit: int = 2000) -> str:
    rendered = str(text or "")
    return rendered if len(rendered) <= limit else rendered[:limit] + "... (truncated)"


def _runtime_secret_pairs(credentials: Dict[str, str]) -> List[tuple[str, str]]:
    """Map runtime credential values to safe placeholders for logs/prompts."""
    pairs: List[tuple[str, str]] = []
    username = str((credentials or {}).get("username") or "").strip()
    password = str((credentials or {}).get("password") or "").strip()
    if username:
        pairs.append((username, "__PERSONA_USERNAME__"))
    if password:
        pairs.append((password, "__PERSONA_PASSWORD__"))
    return pairs


def _redact_runtime_secrets(value: Any, credentials: Dict[str, str]) -> Any:
    """Recursively redact runtime credentials from strings, dicts, and lists."""
    pairs = _runtime_secret_pairs(credentials)
    if not pairs:
        return value
    if isinstance(value, dict):
        return {key: _redact_runtime_secrets(item, credentials) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_runtime_secrets(item, credentials) for item in value]
    if not isinstance(value, str):
        return value

    redacted = value
    for secret, placeholder in pairs:
        redacted = redacted.replace(secret, placeholder)
    return redacted


def _cap_text(text: Any, limit: int, label: str = "truncated") -> str:
    rendered = str(text or "")
    if len(rendered) <= limit:
        return rendered
    return rendered[:limit] + f"\n... ({label}, {len(rendered)} chars total)"


class PersonaAgent:
    def __init__(self, user: dict, scenario: dict = None, config: Config = None,
                 use_mcp: bool = False):
        """
        Parameters
        ----------
        user       : persona dict loaded from personas/*.json
        scenario   : scenario dict loaded from scenarios/*.yaml
        config     : global Config; defaults to Config() if omitted
        use_mcp    : when True, ``run_with_mcp()`` is available to drive the
                     browser autonomously via the Playwright MCP server instead
                     of the manual ReAct loop in main.py.
        """
        self.user = user
        self.scenario = scenario
        self.config = config or Config()
        self.use_mcp = use_mcp

        # Build system prompt with persona and scenario
        with langfuse_observation(
            "prompt.build_system_prompt",
            as_type="span",
            metadata={
                "persona_id": user.get("id") or user.get("persona_id"),
                "scenario_name": scenario.get("name") if isinstance(scenario, dict) else None,
            },
        ) as prompt_observation:
            self.system_prompt = build_system_prompt(user, scenario)
            langfuse_update_observation(
                prompt_observation,
                output={"prompt_chars": len(self.system_prompt)},
            )
        self.history: List = []

        # History limit: 2 derniers échanges (keep within token budget)
        self.max_history_length = 2

        # Initialize the LLM based on config
        self.llm = self._init_llm()
        self.vision_llm = self._init_vision_llm()

        # BROWSER USE INTEGRATION — START
        self._last_screenshot: Optional[str] = None
        # GEMINI VISION — START
        # Determine which API key to check based on vision provider
        _vision_provider = self.config.vision_provider
        if _vision_provider == "google":
            _vision_key_available = bool(os.getenv("GOOGLE_API_KEY"))
            _vision_key_name = "GOOGLE_API_KEY"
            _vision_model_display = f"gemini ({self.config.vision_model})"
        elif _vision_provider == "openai":
            _vision_key_available = bool(os.getenv("OPENAI_API_KEY"))
            _vision_key_name = "OPENAI_API_KEY"
            _vision_model_display = f"gpt-4o-mini"
        elif _vision_provider == "github":
            _vision_key_available = bool(os.getenv("GITHUB_TOKEN"))
            _vision_key_name = "GITHUB_TOKEN"
            _vision_model_display = self.config.vision_model
        elif _vision_provider == "ollama":
            _vision_key_available = True
            _vision_key_name = "OLLAMA_LOCAL"
            _vision_model_display = self.config.vision_model
        else:
            _vision_key_available = False
            _vision_key_name = "API_KEY"
            _vision_model_display = self.config.vision_model

        self._attach_observation_images = bool(
            self.config.vision_enabled
            and self.config.sandbox
            and _vision_key_available
        )
        
        if self.config.vision_enabled and not _vision_key_available:
            print(f"ℹ Vision disabled: {_vision_key_name} not set in .env")
        elif self.config.vision_enabled and _vision_key_available:
            print(f"✅ Vision enabled: screenshots → {_vision_model_display}")
        # GEMINI VISION — END
        # BROWSER USE INTEGRATION — END
    
    def _init_llm(self) -> ChatOpenAI:

        provider = self.config.llm_provider

        if provider == "github":
            # GitHub Models - new endpoint
            api_key = os.getenv("GITHUB_TOKEN")
            base_url = self.config.llm_base_url or "https://models.github.ai/inference"
        elif provider == "openai":
            # Direct OpenAI
            api_key = os.getenv("OPENAI_API_KEY")
            base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
        elif provider == "ollama":
            # Local Ollama
            api_key = "ollama"  # Ollama doesn't need a real key
            base_url = "http://localhost:11434/v1"
        # GEMINI MAIN LLM — START
        elif provider == "google":
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                google_key = os.getenv("GOOGLE_API_KEY")
                if not google_key:
                    print("⚠ GOOGLE_API_KEY not set — falling back to GitHub")
                    api_key = os.getenv("GITHUB_TOKEN")
                    base_url = "https://models.github.ai/inference"
                    return ChatOpenAI(
                        model="openai/gpt-4o-mini",
                        base_url=base_url,
                        api_key=api_key,
                        temperature=self.config.llm_temperature,
                        max_tokens=self.config.llm_max_tokens,
                    )
                return ChatGoogleGenerativeAI(
                    model=self.config.llm_model,
                    google_api_key=google_key,
                    temperature=self.config.llm_temperature,
                    max_output_tokens=self.config.llm_max_tokens,
                )
            except ImportError:
                print("⚠ langchain-google-genai not installed")
                print("  Run: pip install langchain-google-genai")
                raise
            except Exception as e:
                print(f"⚠ Gemini main LLM init failed: {e}")
                raise
        # GEMINI MAIN LLM — END
        else:
            # Default to GitHub Models
            api_key = os.getenv("GITHUB_TOKEN")
            base_url = "https://models.github.ai/inference"
        
        return ChatOpenAI(
            model=self.config.llm_model,
            temperature=self.config.llm_temperature,
            base_url=base_url,
            api_key=api_key,
            max_tokens=self.config.llm_max_tokens
        )

    def _init_vision_llm(self) -> ChatOpenAI:
        """Create a dedicated vision LLM and gracefully fall back to main LLM."""
        if (self.config.vision_provider == self.config.llm_provider and
                self.config.vision_model == self.config.llm_model):
            return self.llm

        provider = self.config.vision_provider
        api_key = None
        base_url = None

        # GEMINI VISION — START
        if provider == "google":
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                google_key = os.getenv("GOOGLE_API_KEY")
                if not google_key:
                    print("⚠ GOOGLE_API_KEY not set in .env — vision falls back to main LLM")
                    return self.llm
                gemini = ChatGoogleGenerativeAI(
                    model=self.config.vision_model,
                    google_api_key=google_key,
                    temperature=self.config.llm_temperature,
                    max_output_tokens=self.config.vision_max_tokens,
                )
                print(f"✅ Gemini vision LLM initialized: {self.config.vision_model}")
                return gemini
            except ImportError:
                print("⚠ langchain-google-genai not installed.")
                print("  Run: pip install langchain-google-genai")
                return self.llm
            except Exception as e:
                print(f"⚠ Gemini init failed: {e} — falling back to main LLM")
                return self.llm
        # GEMINI VISION — END

        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                return self.llm
            base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
        elif provider == "github":
            api_key = os.getenv("GITHUB_TOKEN")
            base_url = self.config.llm_base_url or "https://models.github.ai/inference"
        elif provider == "ollama":
            api_key = "ollama"
            base_url = "http://localhost:11434/v1"

        try:
            return ChatOpenAI(
                model=self.config.vision_model,
                temperature=self.config.llm_temperature,
                base_url=base_url,
                api_key=api_key,
                max_tokens=self.config.vision_max_tokens,
            )
        except Exception:
            return self.llm
    
    def _build_user_message(self, page_content: str, page_url: str, step: int) -> str:
        return TraceFormatter._build_user_message(page_content, page_url, step)

    @staticmethod
    def _normalized_ascii_text(value: Any) -> str:
        text = str(value or "").lower()
        return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

    @staticmethod
    def _contains_term(text: str, term: str, *, prefix: bool = False) -> bool:
        normalized = PersonaAgent._normalized_ascii_text(text)
        term = PersonaAgent._normalized_ascii_text(term).strip()
        if not normalized or not term:
            return False
        if any(char in term for char in (" ", "-", "/")):
            return term in normalized
        suffix = r"\w*" if prefix else ""
        return bool(re.search(rf"\b{re.escape(term)}{suffix}\b", normalized))

    @staticmethod
    def _contains_any_term(text: str, terms: tuple[str, ...], *, prefixes: tuple[str, ...] = ()) -> bool:
        return any(
            PersonaAgent._contains_term(text, term, prefix=term in prefixes)
            for term in terms
        )

    @staticmethod
    def _looks_like_commit_click_text(text: str) -> bool:
        normalized = PersonaAgent._normalized_ascii_text(text)
        return bool(re.search(r"\b(?:publish|submit|confirm|finish)\b|\bsave\b", normalized))

    @staticmethod
    def _objective_profile(objective: str) -> Dict[str, Any]:
        """Classify the current objective into a generic verification profile."""
        goal = str(objective or "").strip().lower()
        create_markers = [
            "create", "new", "add", "publish", "submit", "build",
            "creer", "créer", "ajouter", "publier", "soumettre", "construire",
        ]
        purchase_markers = [
            "cart", "checkout", "add to cart", "buy", "purchase",
            "panier", "acheter", "achat", "commander",
        ]
        login_markers = ["login", "sign in", "log in", "authenticate", "connexion", "connecter"]

        if PersonaAgent._contains_any_term(goal, tuple(create_markers)):
            return {"kind": "create", "requires_strict_done": True}
        if PersonaAgent._contains_any_term(goal, tuple(purchase_markers)):
            return {"kind": "purchase", "requires_strict_done": True}
        if PersonaAgent._contains_any_term(goal, tuple(login_markers)):
            return {"kind": "login", "requires_strict_done": True}
        return {"kind": "generic", "requires_strict_done": False}

    @staticmethod
    def _init_verification_state(profile_kind: str) -> Dict[str, Any]:
        base = {"profile_kind": profile_kind}
        if profile_kind == "purchase":
            base.update({
                "added_to_cart_seen": False,
                "cart_page_seen": False,
                "cart_item_seen": False,
            })
        elif profile_kind == "create":
            base.update({
                "creation_surface_seen": False,
                "meaningful_input_seen": False,
                "submit_action_seen": False,
                "post_submit_evidence_seen": False,
                "created_record_name": "",
                "pre_submit_values": [],
                "submitted_values": [],
            })
        elif profile_kind == "login":
            base.update({
                "auth_surface_seen": False,
                "post_auth_state_seen": False,
            })
        return base

    def _update_objective_verification(
        self,
        verification_state: Dict[str, Any],
        result_str: str,
        result_for_llm: str,
        action_name: Optional[str],
        action_input: Any,
    ) -> bool:
        """Update generic objective-specific verification state from the latest observation."""
        profile_kind = verification_state.get("profile_kind", "generic")
        observed = f"{result_str}\n{result_for_llm}".lower()

        if profile_kind == "purchase":
            if re.search(r"added to cart|product has been added|successfully added", observed):
                verification_state["added_to_cart_seen"] = True

            url_match = re.search(r"page url:\s*(\S+)", observed)
            in_cart_page = False
            if url_match:
                current_url = url_match.group(1)
                in_cart_page = bool(re.search(r"view_cart|cart\.html|/cart|checkout", current_url))
            if in_cart_page:
                verification_state["cart_page_seen"] = True
                has_price = re.search(r"(?:rs\.?|usd|eur|gbp|\$|â‚¬|Â£)\s*[\d.,]+", observed)
                has_cart_terms = re.search(
                    r"shopping cart|checkout|place order|remove|delete|qty|quantity|total",
                    observed,
                )
                if has_price and has_cart_terms:
                    verification_state["cart_item_seen"] = True

            return bool(
                verification_state["cart_page_seen"]
                and (
                    verification_state["added_to_cart_seen"]
                    or verification_state["cart_item_seen"]
                )
            )

        if profile_kind == "create":
            current_url = ""
            url_match = re.search(r"url:\s*(\S+)", observed)
            if url_match:
                current_url = url_match.group(1)
            filled_values = self._extract_filled_form_values(f"{result_str}\n{result_for_llm}")
            if filled_values and not verification_state.get("submit_action_seen"):
                verification_state["pre_submit_values"] = self._merge_field_values(
                    verification_state.get("pre_submit_values") or [],
                    filled_values,
                )
                record_name = self._infer_record_name_from_values(filled_values)
                if record_name and not verification_state.get("created_record_name"):
                    verification_state["created_record_name"] = record_name
            scenario_expectations = self._extract_scenario_expectations()
            expected_record_name = self._clean_scenario_literal(
                scenario_expectations.get("form_name", "")
                or scenario_expectations.get("project_name", "")
                or verification_state.get("created_record_name", "")
            ).lower()

            # Generic detection of a creation/edit surface:
            #  - URL signals (/new, /create, /builder, /edit), OR
            #  - any visible labeled control marked required (label ending in '*'), OR
            #  - the literal token "required" appears in the observation.
            creation_surface = (
                bool(re.search(r"/new\b|/create\b|/builder\b|/edit\b", current_url))
                or bool(re.search(
                    r'(?:textbox|combobox|textarea)\s+"[^"]*\*[^"]*"|\brequired\b',
                    observed,
                ))
            )
            if creation_surface:
                verification_state["creation_surface_seen"] = True

            if action_name in ("browser_type", "browser_fill_form", "browser_select_option"):
                verification_state["meaningful_input_seen"] = True

            if action_name == "browser_click":
                click_text = json.dumps(action_input, ensure_ascii=False).lower() if action_input is not None else ""
                clicked_label = ""
                if isinstance(action_input, dict):
                    clicked_label = str(action_input.get("_visible_label") or "").lower()
                submit_text = f"{click_text} {clicked_label}"
                if self._looks_like_commit_click_text(submit_text):
                    verification_state["submit_action_seen"] = True
                    if not verification_state.get("submitted_values"):
                        verification_state["submitted_values"] = list(
                            verification_state.get("pre_submit_values") or []
                        )

            left_creation_surface = verification_state["creation_surface_seen"] and not creation_surface and bool(current_url)
            created_name_visible = bool(expected_record_name and expected_record_name in observed)
            has_success_message = bool(re.search(
                r"successfully\s+(?:created|published|saved|updated)|\b(?:published|saved|updated|completed)\b|confirmation",
                observed,
            ))
            has_post_create_state = bool(re.search(
                r"newly created|visible result|created form|published form|saved form|created project|saved project|project details",
                observed,
            )) or created_name_visible
            left_creation_surface_with_proof = bool(
                left_creation_surface
                and (
                    created_name_visible
                    or ActionExecutor._looks_like_collection_url(current_url)
                    or ActionExecutor._looks_like_detail_url(current_url)
                )
            )
            if verification_state["submit_action_seen"] and (
                has_success_message
                or has_post_create_state
                or left_creation_surface_with_proof
            ):
                verification_state["post_submit_evidence_seen"] = True

            scenario_requirements = self._create_post_submit_requirements(verification_state)
            if scenario_requirements["required"]:
                if verification_state.get("created_record_name") and not scenario_requirements.get("record_name"):
                    scenario_requirements = dict(scenario_requirements)
                    scenario_requirements["record_name"] = verification_state.get("created_record_name", "")
                verification_state["post_submit_evidence_seen"] = self._create_post_submit_requirements_met(
                    observed,
                    current_url,
                    scenario_requirements,
                )

            return bool(
                verification_state["creation_surface_seen"]
                and verification_state["meaningful_input_seen"]
                and verification_state["submit_action_seen"]
                and verification_state["post_submit_evidence_seen"]
            )

        if profile_kind == "login":
            if any(token in observed for token in ["sign-in", "enter your password", "authentication page", "auth context"]):
                verification_state["auth_surface_seen"] = True
            if verification_state["auth_surface_seen"] and not any(
                token in observed for token in ["sign-in", "enter your password", "auth context"]
            ):
                verification_state["post_auth_state_seen"] = True
            return bool(verification_state["auth_surface_seen"] and verification_state["post_auth_state_seen"])

        return False

    @staticmethod
    def _clean_verification_label(label: str) -> str:
        label = re.sub(r"\s*\*\s*$", "", str(label or "").strip())
        return " ".join(label.split())

    @classmethod
    def _extract_filled_form_values(cls, text: str) -> List[Dict[str, Any]]:
        """Extract filled visible form values without binding to a specific domain."""
        values: List[Dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for match in re.finditer(
            r'(textbox|combobox|textarea)\s+"([^"]+)"[^\n]*?\bvalue="([^"]*)"',
            str(text or ""),
            flags=re.IGNORECASE,
        ):
            control_type = match.group(1).lower()
            raw_label = match.group(2).strip()
            value = match.group(3).strip()
            label = cls._clean_verification_label(raw_label)
            label_lower = label.lower()
            value_lower = value.lower()
            if not label or not value or value_lower in {"select an option", "none", "null"}:
                continue
            if any(token in label_lower for token in ("password", "search", "filter")):
                continue
            key = (label_lower, value_lower)
            if key in seen:
                continue
            seen.add(key)
            values.append({
                "label": label,
                "value": value,
                "control_type": control_type,
                "required": "*" in raw_label,
            })
        return values

    @staticmethod
    def _merge_field_values(
        existing: List[Dict[str, Any]],
        incoming: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {}
        for item in existing + incoming:
            label = str(item.get("label") or "").strip()
            value = str(item.get("value") or "").strip()
            if not label or not value:
                continue
            key = label.lower()
            merged[key] = {
                "label": label,
                "value": value,
                "control_type": item.get("control_type", ""),
                "required": bool(item.get("required")),
            }
        return list(merged.values())

    @classmethod
    def _infer_record_name_from_values(cls, values: List[Dict[str, Any]]) -> str:
        for item in values:
            label = str(item.get("label") or "").lower()
            if re.search(r"\b(name|title)\b", label) and not re.search(r"\b(user|applicant|organisation|organization)\b", label):
                return str(item.get("value") or "").strip()
        return ""

    @staticmethod
    def _looks_like_verification_field_label(label: str) -> bool:
        """Avoid treating navigation labels and actions as saved-record fields."""
        normalized = " ".join(str(label or "").strip().lower().split())
        if not normalized:
            return False
        if normalized in {
            "projects", "forms", "users", "home", "save", "submit", "publish",
            "create", "create project", "create form", "cancel", "close", "back",
        }:
            return False
        if re.search(r"\b(?:click|open|navigate|proceed|continue|visible|button|action)\b", normalized):
            return False
        return bool(re.search(
            r"\b(?:name|title|type|status|round|organisation|organization|applicant|category|date|deadline|email|role|amount|price|number|id|reference|owner|assignee|department|frequency)\b",
            normalized,
        ))

    @staticmethod
    def _extract_scenario_verification_fields(scenario_text: str) -> List[Dict[str, Any]]:
        """Extract generic success criteria such as '"Field" of Value'."""
        fields: List[Dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        text = str(scenario_text or "")
        patterns = [
            r'["“]([^"”]+)["”]\s+(?:of|as|is|=|to)\s+(.+?)(?=\s+and\s+(?:an?\s+)?["“]|[.;\n]|$)',
            r'\bselect(?:ing)?\s+(.+?)\s+(?:as|for)\s+(?:the\s+)?([A-Z][A-Za-z0-9 /&_-]{2,40})(?=[.;,\n]|$)',
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, text):
                if pattern.startswith(r'\bselect'):
                    value = " ".join(match.group(1).split()).strip(" .,:;\"'")
                    label = " ".join(match.group(2).split()).strip(" :")
                else:
                    label = " ".join(match.group(1).split()).strip(" :")
                    value = " ".join(match.group(2).split()).strip(" .,:;\"'")
                if not label or not value:
                    continue
                if not PersonaAgent._looks_like_verification_field_label(label):
                    continue
                if len(value) > 80:
                    value = re.split(r"\s+(?:and|then|before|after)\s+", value, maxsplit=1)[0].strip()
                key = (label.lower(), value.lower())
                if key in seen:
                    continue
                seen.add(key)
                fields.append({"label": label, "value": value, "source": "scenario"})
        return fields

    def _create_post_submit_requirements(self, verification_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Infer generic post-submit verification requirements from scenario and persona."""
        scenario = self.scenario or {}
        text_parts: List[str] = []
        for key in ("name", "objectif", "description"):
            if scenario.get(key):
                text_parts.append(str(scenario.get(key)))

        key_actions = scenario.get("key_actions") or []
        success_criteria = scenario.get("success_criteria") or []
        if isinstance(key_actions, str):
            key_actions = key_actions.splitlines()
        if isinstance(success_criteria, str):
            success_criteria = success_criteria.splitlines()
        text_parts.extend(str(item) for item in key_actions if str(item).strip())
        text_parts.extend(str(item) for item in success_criteria if str(item).strip())

        scenario_text = " ".join(text_parts).lower()
        scenario_text_original = " ".join(text_parts)
        expectations = self._extract_scenario_expectations()
        runtime_profile = self._persona_runtime_profile(self.user)
        execution_policy = getattr(self, "_execution_policy", None) or self._persona_execution_policy(
            self.user,
            runtime_profile,
            self.scenario,
        )
        verification_depth = execution_policy.get("verification_depth", "normal")
        post_save_behavior = execution_policy.get("post_save_behavior", "list_then_details_if_needed")
        thorough_persona = verification_depth == "deep" or post_save_behavior == "open_details_and_verify"
        minimal_persona = verification_depth == "minimal" or post_save_behavior == "list_check_only"
        submitted_values = list((verification_state or {}).get("submitted_values") or [])
        record_name = (
            expectations.get("project_name", "")
            or expectations.get("form_name", "")
            or (verification_state or {}).get("created_record_name", "")
        )
        field_checks = self._extract_scenario_verification_fields(scenario_text_original)

        scenario_words = set(re.findall(r"[a-z0-9]+", scenario_text))
        if not minimal_persona:
            for item in submitted_values:
                label = str(item.get("label") or "").strip()
                value = str(item.get("value") or "").strip()
                label_words = set(re.findall(r"[a-z0-9]+", label.lower()))
                if not label or not value or not label_words:
                    continue
                if (
                    self._looks_like_verification_field_label(label)
                    and label_words.issubset(scenario_words)
                    and not any(
                    existing.get("label", "").lower() == label.lower()
                    and existing.get("value", "").lower() == value.lower()
                    for existing in field_checks
                    )
                ):
                    field_checks.append({"label": label, "value": value, "source": "scenario"})

        if thorough_persona and submitted_values:
            for item in submitted_values:
                label = str(item.get("label") or "").strip()
                value = str(item.get("value") or "").strip()
                label_lower = label.lower()
                if not label or not value:
                    continue
                if label_lower in {"description"}:
                    continue
                if not self._looks_like_verification_field_label(label):
                    continue
                if not (item.get("required") or item.get("control_type") == "combobox" or re.search(r"\b(name|title)\b", label_lower)):
                    continue
                if not any(
                    existing.get("label", "").lower() == label_lower
                    and existing.get("value", "").lower() == value.lower()
                    for existing in field_checks
                ):
                    field_checks.append({"label": label, "value": value, "source": "persona"})

        requires_saved_record = bool(re.search(
            r"\b(?:verify|check|confirm|ensure|review)\b|appears?\s+in\s+the\s+\w+\s+list|new\s+\w+\s+appears?|saved\s+\w+|created\s+\w+|associated|association|linked?",
            scenario_text,
        )) or thorough_persona
        if minimal_persona and re.search(r"\bstatus\b.*\b(?:visible|displayed|screen)\b|\b(?:visible|displayed)\b.*\bstatus\b", scenario_text):
            # A fast-path "status visible" assertion only needs post-save screen/list/detail evidence.
            # It must not promote the run into field-by-field detail or Edit inspection.
            field_checks = [
                item for item in field_checks
                if str(item.get("source") or "").lower() not in {"scenario", "persona"}
            ]

        return {
            "required": bool(requires_saved_record or field_checks),
            "record_name": record_name,
            "project_name": expectations.get("project_name", "") or expectations.get("form_name", ""),
            "field_checks": field_checks,
            "submitted_values": submitted_values,
            "requires_saved_record": requires_saved_record,
            "thorough_persona": thorough_persona,
            "minimal_persona": minimal_persona,
            "verification_depth": verification_depth,
            "post_save_behavior": post_save_behavior,
            "detail_verification_required": thorough_persona and not minimal_persona,
        }

    @staticmethod
    def _create_post_submit_requirements_met(
        observed: str,
        current_url: str,
        requirements: Dict[str, Any],
    ) -> bool:
        """Check scenario-specific post-save evidence in the latest observation."""
        if not requirements.get("required"):
            return True

        expected_name = str(
            requirements.get("record_name")
            or requirements.get("project_name")
            or ""
        ).strip().lower()
        evidence = "\n".join(
            line for line in observed.splitlines()
            if not re.search(
                r"\bfilter\s+|search\s+all\s+columns|sort\s+ascending|pin\s+column|\bcreate\s+\w+"
                r"|typed confirmed|input value echo|post-save verification required|strict_done_status",
                line,
            )
        )
        evidence_lower = evidence.lower()
        detail_evidence_lines = []
        for line in evidence.splitlines():
            line_lower = line.lower()
            if re.search(
                r"grid record open recovery|recovery result|visible data rows|data grid rows|\browtext\b",
                line_lower,
            ):
                continue
            detail_evidence_lines.append(line)
        detail_evidence_lower = "\n".join(detail_evidence_lines).lower()
        current_path = urlparse(current_url or "").path.lower()
        detail_like_url = bool(
            re.search(r"/(?:view|details?|edit)(?:/|$)", current_path)
            or re.search(r"/[^/]+/[^/]{6,}/?$", current_path)
        )
        detail_like_observation = bool(re.search(
            r"\b(?:page|screen|heading|title|section)\s*[:=-]?\s*[^\n]*(?:details?|overview|summary)\b"
            r"|\b(?:record|project|item|form)\s+details\b"
            r"|\bread-only inspection\b",
            evidence_lower,
        ))

        if requirements.get("requires_saved_record"):
            if expected_name and expected_name not in evidence_lower:
                return False
            if not expected_name and not re.search(
                r"\b(details|view|saved|created|successfully|id|status)\b",
                evidence_lower,
            ):
                return False

        if requirements.get("detail_verification_required"):
            if not (detail_like_url or detail_like_observation):
                return False
            if requirements.get("field_checks"):
                for item in requirements.get("field_checks") or []:
                    value = str(item.get("value") or "").strip().lower()
                    if value and value not in detail_evidence_lower:
                        return False

        for item in requirements.get("field_checks") or []:
            label = str(item.get("label") or "").strip().lower()
            value = str(item.get("value") or "").strip().lower()
            field_evidence = detail_evidence_lower if requirements.get("detail_verification_required") else evidence_lower
            if value and value not in field_evidence:
                return False
            if label and label in field_evidence:
                continue
            if value:
                continue
            if label and label not in field_evidence:
                return False

        return True

    @staticmethod
    def _create_post_submit_guidance(requirements: Dict[str, Any]) -> str:
        """Tell the agent exactly how to collect required post-save evidence."""
        if not requirements.get("required"):
            return ""

        expected_name = str(
            requirements.get("record_name")
            or requirements.get("project_name")
            or ""
        ).strip()
        required_checks = []
        if requirements.get("requires_saved_record"):
            if requirements.get("detail_verification_required"):
                required_checks.append("the saved record detail page is opened and inspected")
            else:
                required_checks.append("the saved record is visible in the list or on a detail page")
        for item in requirements.get("field_checks") or []:
            label = str(item.get("label") or "").strip()
            value = str(item.get("value") or "").strip()
            if label and value:
                required_checks.append(f"{label} = {value}")
            elif label:
                required_checks.append(label)

        search_hint = ""
        if expected_name:
            search_hint = (
                f' Search for "{expected_name}" using the visible global search or '
                "the most relevant column filter if the row is not immediately visible."
            )

        checks_text = "; ".join(required_checks) if required_checks else "the requested saved-record details are visible"
        persona_hint = ""
        if requirements.get("detail_verification_required"):
            persona_hint = (
                " Because this run requires deep verification, list-row evidence alone is not enough. "
                "Search or filter for the saved record, open its View/details page, and verify the important fields there before DONE. "
                "The recovery row text is only navigation evidence, not final verification evidence. "
                "If the details page hides the values, use Edit only as a read-only inspection fallback; do not change fields there."
            )
        elif requirements.get("minimal_persona"):
            persona_hint = (
                " Because this persona uses minimal verification, a visible success message or matching list row is enough "
                "when it proves every requested success criterion."
            )
        if requirements.get("detail_verification_required"):
            detail_instruction = "Open the saved record's View/detail page before DONE. "
        elif requirements.get("minimal_persona"):
            detail_instruction = (
                "Do not open Edit or perform deep field inspection when a success state, matching list row, "
                "or opened project page already proves the saved status. "
            )
        else:
            detail_instruction = "If the list row does not show every required field, open the saved record's View/detail page. "
        return (
            "\n\nPOST-SAVE VERIFICATION REQUIRED: The save action has been attempted, but the scenario "
            "still requires proof of the saved record. Do not start another create flow and do not close the browser yet."
            f"{search_hint} Take a browser_snapshot after filtering or opening the record. "
            f"{detail_instruction}"
            f"{persona_hint} "
            f"Do not answer DONE until this evidence is visible: {checks_text}."
        )

    @staticmethod
    def _build_open_record_from_grid_script(record_name: str) -> str:
        """Build a generic browser_evaluate function that opens a visible grid/list record."""
        record_json = json.dumps(str(record_name or ""))
        return f"""() => {{
            const target = {record_json};
            const norm = (value) => String(value || '')
                .replace(/\\s+/g, ' ')
                .trim()
                .toLowerCase();
            const targetNorm = norm(target);
            const visible = (el) => {{
                if (!el) return false;
                const style = window.getComputedStyle(el);
                const rect = el.getBoundingClientRect();
                return style.display !== 'none'
                    && style.visibility !== 'hidden'
                    && Number(style.opacity || 1) !== 0
                    && rect.width > 0
                    && rect.height > 0;
            }};
            const labelOf = (el) => norm(
                el.getAttribute('aria-label')
                || el.getAttribute('title')
                || el.innerText
                || el.textContent
                || ''
            );
            const rows = Array.from(document.querySelectorAll(
                '[role="row"], .MuiDataGrid-row, tr, [data-rowindex]'
            )).filter(visible);
            const row = rows.find((candidate) => norm(candidate.innerText || candidate.textContent).includes(targetNorm));
            if (!targetNorm) {{
                return {{ opened: false, reason: 'missing record name' }};
            }}
            if (!row) {{
                return {{
                    opened: false,
                    reason: 'record row not found',
                    visibleRows: rows.slice(0, 5).map((candidate) => norm(candidate.innerText || candidate.textContent).slice(0, 160)),
                }};
            }}

            row.scrollIntoView({{ block: 'center', inline: 'nearest' }});
            const clickableSelector = [
                'a[href]',
                'button',
                '[role="button"]',
                '[aria-label]',
                '[title]',
                '[tabindex]:not([tabindex="-1"])'
            ].join(',');
            const clickables = Array.from(row.querySelectorAll(clickableSelector))
                .filter(visible)
                .filter((el) => {{
                    const label = labelOf(el);
                    const role = norm(el.getAttribute('role'));
                    const type = norm(el.getAttribute('type'));
                    return !/checkbox|radio/.test(role)
                        && !/checkbox|radio/.test(type)
                        && !/sort|filter|pin|clear/.test(label);
                }});
            const preferred = clickables.find((el) => /view|details?|open|edit/.test(labelOf(el)));
            const linked = clickables.find((el) => el.tagName && el.tagName.toLowerCase() === 'a');
            const anyClickable = preferred || linked || clickables[0];
            if (anyClickable) {{
                anyClickable.scrollIntoView({{ block: 'center', inline: 'center' }});
                anyClickable.click();
                return {{
                    opened: true,
                    method: preferred ? 'preferred row action' : linked ? 'row link' : 'first row action',
                    actionLabel: labelOf(anyClickable).slice(0, 120),
                    rowText: norm(row.innerText || row.textContent).slice(0, 240),
                }};
            }}

            const cells = Array.from(row.querySelectorAll('[role="gridcell"], td, [data-field]')).filter(visible);
            const nameCell = cells.find((cell) => norm(cell.innerText || cell.textContent).includes(targetNorm));
            const targetCell = nameCell || cells.find((cell) => norm(cell.innerText || cell.textContent).length > 0) || row;
            targetCell.scrollIntoView({{ block: 'center', inline: 'center' }});
            targetCell.click();
            targetCell.dispatchEvent(new MouseEvent('dblclick', {{ bubbles: true, cancelable: true, view: window }}));
            return {{
                opened: true,
                method: nameCell ? 'record cell click/doubleclick' : 'row click/doubleclick',
                rowText: norm(row.innerText || row.textContent).slice(0, 240),
            }};
        }}"""

    @staticmethod
    def _strict_done_status_text(verification_state: Dict[str, Any]) -> str:
        return TraceFormatter._strict_done_status_text(verification_state)
    
    def _trim_history(self):
        
        max_messages = self.max_history_length * 2  # 2 messages per exchange
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    @staticmethod
    def _message_to_text(message: Any) -> str:
        """Flatten LangChain message content into plain text."""
        return TraceFormatter._message_to_text(message)

    @staticmethod
    def _build_credentials_guidance(credentials: Dict[str, str]) -> str:
        """Build generic credential instructions for the MCP prompt."""
        return TraceFormatter._build_credentials_guidance(credentials)

    @classmethod
    def _resolve_forced_credentials(cls, credentials: Dict[str, str] | None) -> Dict[str, str]:
        """Return the credentials provided by the current strategy/request."""
        return dict(credentials or {})

    @staticmethod
    def _coerce_auth_text(
        action_input: Dict[str, Any],
        credentials: Dict[str, str],
        auth_surface_active: bool,
    ) -> Dict[str, Any]:
        """
        Keep navigation LLM-driven, but force exact credentials whenever the agent types on an auth page.
        """
        return ActionExecutor._coerce_auth_text(action_input, credentials, auth_surface_active)

    @staticmethod
    def _persona_runtime_profile(user: Dict[str, Any]) -> Dict[str, Any]:
        """Convert persona traits into runtime pacing and waiting preferences."""
        vitesse = str(user.get("vitesse_navigation", "moyenne") or "moyenne").strip().lower()
        style = str(user.get("style_navigation", "normal") or "normal").strip().lower()
        tolerance = str(user.get("tolerance_erreurs", "haute") or "haute").strip().lower()
        try:
            patience = int(float(user.get("patience_attente_sec", 8) or 8))
        except (TypeError, ValueError):
            patience = 8

        careful = "prudent" in style or tolerance in {"faible", "low"}
        impulsive = "impulsif" in style or "impulsive" in style
        fast = vitesse == "rapide"
        slow = vitesse in {"lente", "lent"}

        preferred_wait = max(2, min(15, round(patience / 2)))
        if careful or slow:
            preferred_wait = min(15, preferred_wait + 2)
        if impulsive or fast:
            preferred_wait = max(1, preferred_wait - 2)

        consecutive_wait_limit = 2
        if patience >= 12 or careful:
            consecutive_wait_limit = 3
        elif patience <= 4 or impulsive:
            consecutive_wait_limit = 1

        return {
            "careful": careful,
            "fast": fast,
            "slow": slow,
            "impulsive": impulsive,
            "preferred_wait_seconds": preferred_wait,
            "consecutive_wait_limit": consecutive_wait_limit,
            "behavior_summary": (
                "Move deliberately, verify visible state transitions, and allow the interface a little time to update."
                if careful else
                "Use the shortest visible path, avoid extra checks, and change course quickly when nothing happens."
                if impulsive else
                "Follow the visible workflow at a balanced pace and wait briefly when the page appears to be progressing."
            ),
        }

    @staticmethod
    def _persona_execution_policy(
        user: Dict[str, Any],
        runtime_profile: Dict[str, Any],
        scenario: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Derive behaviorally meaningful execution rules from persona traits and scenario wording."""
        text = " ".join(
            str(user.get(key) or "")
            for key in (
                "vitesse_navigation",
                "style_navigation",
                "tolerance_erreurs",
                "description",
                "goals",
                "pain_points",
                "comportement",
                "behavior",
            )
        ).lower()
        normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
        scenario_text_parts: List[str] = []
        if isinstance(scenario, dict):
            for key in ("name", "objectif", "description"):
                if scenario.get(key):
                    scenario_text_parts.append(str(scenario.get(key)))
            for key in ("key_actions", "success_criteria"):
                value = scenario.get(key) or []
                if isinstance(value, str):
                    scenario_text_parts.append(value)
                else:
                    scenario_text_parts.extend(str(item) for item in value if str(item).strip())
        scenario_text = " ".join(scenario_text_parts).lower()
        normalized_scenario = unicodedata.normalize("NFKD", scenario_text).encode("ascii", "ignore").decode("ascii")
        user_required_actions = bool(
            isinstance(scenario, dict)
            and (
                scenario.get("actions_are_required")
                or str(scenario.get("source") or "").strip().lower() in {"user_actions", "manual_actions"}
            )
        )

        careful_tokens = (
            "prudent",
            "careful",
            "cautious",
            "verif",
            "review",
            "controle",
            "meticul",
            "detail",
            "precis",
            "faible",
            "low",
            "lent",
            "lente",
            "slow",
        )
        scenario_deep_tokens = (
            "carefully review",
            "careful review",
            "checking for accuracy",
            "check for accuracy",
            "final review",
            "deliberately",
            "inspect",
            "record displays",
            "record display",
            "details page",
            "detail page",
            "view/details",
            "saved values",
            "verify its display",
            "classification fields",
            "all required fields",
            "linked to",
            "correctly linked",
        )
        fast_tokens = (
            "rapide",
            "fast",
            "quick",
            "impuls",
            "shortcut",
            "direct",
            "press",
            "rush",
        )

        prefix_tokens = ("verif", "meticul", "impuls")
        careful_score = sum(
            1 for token in careful_tokens
            if PersonaAgent._contains_term(normalized, token, prefix=token in prefix_tokens)
        )
        scenario_careful_score = sum(
            1 for token in careful_tokens
            if PersonaAgent._contains_term(normalized_scenario, token, prefix=token in prefix_tokens)
        )
        fast_scenario = any(
            PersonaAgent._contains_term(normalized_scenario, token)
            for token in (
                "fast-path",
                "fast path",
                "immediately",
                "directly",
                "quickly",
                "shortest valid path",
            )
        )
        scenario_requires_detail = any(
            PersonaAgent._contains_term(normalized_scenario, token)
            for token in scenario_deep_tokens
        )
        fast_score = sum(
            1 for token in fast_tokens
            if PersonaAgent._contains_term(normalized, token, prefix=token in prefix_tokens)
        )
        if runtime_profile.get("careful"):
            careful_score += 2
        if runtime_profile.get("slow"):
            careful_score += 1
        if runtime_profile.get("impulsive"):
            fast_score += 2
        if PersonaAgent._contains_any_term(normalized, ("rapide", "fast", "quick", "direct")):
            fast_score += 2

        if scenario_requires_detail:
            careful_score += 3
        elif scenario_careful_score >= 2:
            careful_score += 1

        fast_persona = bool(fast_score >= 2 or runtime_profile.get("impulsive") or fast_scenario)
        if fast_persona and not scenario_requires_detail:
            return {
                "pace": "fast",
                "verification_depth": "minimal",
                "post_save_behavior": "list_check_only",
                "review_before_submit": False,
                "max_extra_verification_steps": 1,
                "scenario_actions_required": user_required_actions,
                "behavior_summary": (
                    "The persona should complete the same objective with the shortest valid path. "
                    "When a success state, detail URL, or matching list row proves the save/status, do not open details or edit."
                ),
            }

        if scenario_requires_detail or careful_score >= fast_score + 1:
            return {
                "pace": "slow",
                "verification_depth": "deep",
                "post_save_behavior": "open_details_and_verify",
                "review_before_submit": True,
                "max_extra_verification_steps": 4,
                "scenario_actions_required": user_required_actions,
                "behavior_summary": (
                    "The persona should trade speed for certainty: review important inputs, "
                    "then inspect the saved record details before finishing."
                    if not scenario_requires_detail else
                    "The scenario explicitly asks for careful review or record-level displayed fields, "
                    "so the saved record must be opened and inspected before finishing."
                ),
            }

        if fast_score >= careful_score + 1:
            return {
                "pace": "fast",
                "verification_depth": "minimal",
                "post_save_behavior": "list_check_only",
                "review_before_submit": False,
                "max_extra_verification_steps": 1,
                "scenario_actions_required": user_required_actions,
                "behavior_summary": (
                    "The persona should complete the same objective with the shortest valid path "
                    "and avoid optional detail inspection when list evidence is enough."
                ),
            }

        return {
            "pace": "balanced",
            "verification_depth": "normal",
            "post_save_behavior": "list_then_details_if_needed",
            "review_before_submit": False,
            "max_extra_verification_steps": 2,
            "scenario_actions_required": user_required_actions,
            "behavior_summary": (
                "The persona should verify the saved result, but only open details when the list "
                "or success message does not prove the requested criteria."
            ),
        }

    @staticmethod
    def _looks_like_auth_surface(text: str) -> bool:
        """Heuristic detector for login/authentication screens."""
        return DOMParser._looks_like_auth_surface(text)

    @staticmethod
    def _extract_auth_flow_state(text: str) -> Dict[str, Any]:
        """Infer whether an auth page is on identity step or password step."""
        return DOMParser._extract_auth_flow_state(text)

    @staticmethod
    def _auth_identity_value_present(text: str, username: str = "") -> bool:
        """Detect when the identity/email step already contains a typed value."""
        return DOMParser._auth_identity_value_present(text, username)

    @staticmethod
    def _extract_repeated_click_ref(steps: List[Dict[str, Any]], window: int = 3) -> str:
        """Return a repeated click ref when recent steps are the same click with no progress."""
        return ActionExecutor._extract_repeated_click_ref(steps, window)

    @staticmethod
    def _extract_repeated_click_ref_loose(steps: List[Dict[str, Any]], window: int = 4) -> str:
        """Detect repeated clicks on the same ref even when timestamps make previews differ slightly."""
        return ActionExecutor._extract_repeated_click_ref_loose(steps, window)

    @staticmethod
    def _extract_creation_flow_oscillation(steps: List[Dict[str, Any]], window: int = 6) -> bool:
        """Detect bouncing between list and creation pages instead of progressing inside the builder."""
        return ActionExecutor._extract_creation_flow_oscillation(steps, window)

    def _compact_mcp_messages(self, messages: List[Any], system_msg: SystemMessage) -> List[Any]:
        """Shrink MCP conversation history to recover from context overflows."""
        compacted: List[Any] = [system_msg]
        tail = messages[1:]
        if len(tail) > 4:
            tail = tail[-4:]

        for msg in tail:
            text = self._message_to_text(msg)
            if len(text) > 700:
                text = text[:700] + "\n...[truncated]"
            if isinstance(msg, AIMessage):
                compacted.append(AIMessage(content=text))
            else:
                compacted.append(HumanMessage(content=text))
        return compacted

    @staticmethod
    def _result_contains_snapshot(result_text: str) -> bool:
        """Detect MCP results that already contain page/snapshot state worth compressing."""
        return DOMParser._result_contains_snapshot(result_text)

    @staticmethod
    def _extract_visible_ref_labels(text: str) -> Dict[str, str]:
        """Extract a best-effort ref -> visible label map from MCP observations."""
        return DOMParser._extract_visible_ref_labels(text)

    @staticmethod
    def _extract_required_form_field_labels(text: str) -> List[str]:
        """Extract visible required field labels from snapshot/summary text."""
        return DOMParser._extract_required_form_field_labels(text)

    @staticmethod
    def _extract_labeled_field_refs(text: str) -> Dict[str, str]:
        """Extract visible required/non-required textbox/combobox labels to refs."""
        return DOMParser._extract_labeled_field_refs(text)

    @staticmethod
    def _extract_named_items(text: str, item_type: str) -> List[str]:
        """Extract visible labels for a given UI item type from snapshot/summary text."""
        return DOMParser._extract_named_items(text, item_type)

    @classmethod
    def _extract_visible_buttons(cls, text: str) -> List[str]:
        """Extract visible button labels from snapshot/summary text."""
        return DOMParser._extract_visible_buttons(text)

    @classmethod
    def _extract_visible_links(cls, text: str) -> List[str]:
        """Extract visible link labels from snapshot/summary text."""
        return DOMParser._extract_visible_links(text)

    @classmethod
    def _extract_visible_form_controls(cls, text: str) -> List[str]:
        """Extract visible textboxes and comboboxes from snapshot/summary text."""
        return DOMParser._extract_visible_form_controls(text)

    @classmethod
    def _extract_visible_options(cls, text: str) -> List[str]:
        """Extract currently visible dropdown/list option labels."""
        return DOMParser._extract_visible_options(text)

    @staticmethod
    def _extract_page_url(text: str) -> str:
        """Extract the current page URL from observation text when present."""
        return DOMParser._extract_page_url(text)

    @staticmethod
    def _extract_page_title(text: str) -> str:
        """Extract the current page title from observation text when present."""
        return DOMParser._extract_page_title(text)

    @classmethod
    def _build_structured_ui_state(cls, text: str) -> str:
        """Build a compact structured UI summary to help the LLM reason from facts."""
        return DOMParser._build_structured_ui_state(text)

    @staticmethod
    def _observation_is_option_only(text: str) -> bool:
        """Detect when the current observation is mostly an open option list, not the full form."""
        return DOMParser._observation_is_option_only(text)

    @staticmethod
    def _clean_scenario_literal(value: str) -> str:
        """Normalize a scenario-provided literal while preserving the intended visible value."""
        return DOMParser._clean_scenario_literal(value)

    @staticmethod
    def _is_generic_scenario_choice(value: str) -> bool:
        """Ignore scenario placeholders that are not real visible labels or values."""
        return DOMParser._is_generic_scenario_choice(value)

    def _extract_scenario_expectations(self) -> Dict[str, str]:
        """Extract exact field values and component names from scenario key actions."""
        expectations: Dict[str, str] = {}
        key_actions = (self.scenario or {}).get("key_actions") or []
        if isinstance(key_actions, str):
            key_actions = [line.strip() for line in key_actions.splitlines() if line.strip()]

        patterns = [
            ("form_name", r"enter\s+(.+?)\s+in\s+the\s+form\s+name\s*\*\s+field"),
            ("project_name", r"project\s+details\s+including\s+name\s+(.+?)(?:,|\s+type\b|\s+and\b|$)"),
            ("project_name", r"enter\s+(.+?)\s+in\s+the\s+project\s+name\s*\*\s+field"),
            ("application_type", r"application\s+type(?:\"?\s+of)?\s+([A-Za-z][A-Za-z\s-]+?)(?:\.|,|\s+and\b|$)"),
            ("application_type", r"select\s+(.+?)\s+for\s+application\s+type"),
            ("organisation_type", r"organisation\s+type(?:\"?\s+of)?\s+([A-Za-z][A-Za-z\s-]+?)(?:\.|,|\s+and\b|$)"),
            ("organisation_type", r"organization\s+type(?:\"?\s+of)?\s+([A-Za-z][A-Za-z\s-]+?)(?:\.|,|\s+and\b|$)"),
            ("organisation_type", r"select\s+(.+?)\s+for\s+organisation\s+type"),
            ("organisation_type", r"select\s+(.+?)\s+for\s+organization\s+type"),
            ("funding_round", r"funding\s+round(?:\s+link)?\s+(?:is|of|as|to)\s+(.+?)(?:\.|,|$)"),
            ("funding_round", r"select(?:ing)?\s+(.+?)\s+(?:as|for)\s+.*funding\s+round"),
            ("description", r"enter\s+(.+?)\s+in\s+the\s+description\s+field"),
            ("form_type", r"choose\s+(.+?)\s+in\s+the\s+visible\s+form\s+type\s*\*\s+field"),
            ("frequency", r"if\s+frequency\s*\*\s+appears,\s+choose\s+(.+?)\s+in\s+that\s+field"),
            ("mr_type", r"if\s+m&r\s+type\s*\*\s+appears,\s+choose\s+(.+?)\s+in\s+that\s+field"),
            ("builder_component", r"add\s+the\s+(.+?)\s+component"),
            ("submit_action", r"use\s+the\s+visible\s+(.+?)\s+action"),
        ]

        for action in key_actions:
            action_text = " ".join(str(action or "").split()).strip()
            if not action_text:
                continue
            for key, pattern in patterns:
                if key in expectations:
                    continue
                match = re.search(pattern, action_text, flags=re.IGNORECASE)
                if match:
                    literal = self._clean_scenario_literal(match.group(1))
                    if key in {
                        "form_type",
                        "frequency",
                        "mr_type",
                        "builder_component",
                        "submit_action",
                        "application_type",
                        "organisation_type",
                        "funding_round",
                    } and self._is_generic_scenario_choice(literal):
                        continue
                    expectations[key] = literal

        return expectations

    @staticmethod
    def _scenario_expected_text_for_label(label: str, expectations: Dict[str, str]) -> str:
        """Map visible field labels to exact scenario text values."""
        return DOMParser._scenario_expected_text_for_label(label, expectations)

    @staticmethod
    def _scenario_expected_option_for_label(label: str, expectations: Dict[str, str]) -> str:
        """Map visible combobox labels to exact scenario option values."""
        return DOMParser._scenario_expected_option_for_label(label, expectations)

    @staticmethod
    def _find_visible_ref_by_label(ref_labels: Dict[str, str], expected_label: str) -> str:
        """Find the best visible ref whose label matches the expected label text."""
        return DOMParser._find_visible_ref_by_label(ref_labels, expected_label)

    @staticmethod
    def _looks_like_builder_palette_label(label: str) -> bool:
        """Detect builder palette cards/buttons that add components rather than accept text."""
        return DOMParser._looks_like_builder_palette_label(label)

    @staticmethod
    def _builder_content_added_markers(text: str) -> List[str]:
        """Return visible markers that strongly suggest a builder field/section was added."""
        return DOMParser._builder_content_added_markers(text)

    @staticmethod
    def _looks_like_publish_label(label: str) -> bool:
        """Detect finish/commit actions that should be gated when the builder is incomplete."""
        return DOMParser._looks_like_publish_label(label)

    @staticmethod
    def _normalize_visible_option_label(label: str) -> str:
        """Normalize option labels so fuzzy matching works for custom comboboxes."""
        return DOMParser._normalize_visible_option_label(label)

    @staticmethod
    def _extract_option_refs_from_text(text: str) -> "set[str]":
        """Extract visible custom-dropdown option refs from observation text."""
        return DOMParser._extract_option_refs_from_text(text)

    @staticmethod
    def _sanitize_react_output(text: str) -> str:
        """Drop non-ReAct garbage lines once structured output begins."""
        return ActionExecutor._sanitize_react_output(text)

    @staticmethod
    def _extract_first_action(
        ai_text: str,
        tool_names: List[str],
    ) -> "tuple[Optional[str], Dict[str, Any]]":
        """Extract and normalize the first ACTION/ACTION_INPUT block."""
        return ActionExecutor._extract_first_action(ai_text, tool_names)
    
    def decide(self, page_content: str, page_url: str, step: int) -> Dict[str, str]:
        
        # Build the user message
        user_message = self._build_user_message(page_content, page_url, step)
        
        # Build the full message list
        messages = [
            SystemMessage(content=self.system_prompt),
            *self.history,
            HumanMessage(content=user_message)
        ]
        
        # Retry logic with exponential backoff for rate limits
        max_retries = 5
        base_delay = 10  # seconds
        
        for attempt in range(max_retries):
            try:
                # Call the LLM
                with langfuse_observation(
                    "llm.decide",
                    as_type="generation",
                    input={
                        "step": step,
                        "message_count": len(messages),
                        "page_url": page_url,
                    },
                    model=getattr(self.llm, "model_name", None) or self.config.llm_model,
                ) as generation_observation:
                    response = self.llm.invoke(messages)
                    response_text = response.content
                    # Must run inside the `with`: exiting ends the Langfuse span,
                    # after which usage/cost updates are dropped.
                    record_generation_usage(
                        generation_observation,
                        response,
                        provider=self.config.llm_provider,
                        model=getattr(self.llm, "model_name", None) or self.config.llm_model,
                        output=_short_observability_text(response_text),
                    )

                # Get token count if available (OpenAI-compatible usage metadata)
                token_count = 0
                if hasattr(response, 'response_metadata'):
                    meta = response.response_metadata
                    usage = meta.get('token_usage') or meta.get('usage') or {}
                    token_count = usage.get('total_tokens', 0)
                
                # Parse the response
                parsed = parse_response(response_text)
                
                # Add raw response and token count to parsed result
                parsed['raw_response'] = response_text
                parsed['token_count'] = token_count
                parsed['input_preview'] = user_message[:500]
                
                # Add to history
                self.history.append(HumanMessage(content=user_message))
                self.history.append(AIMessage(content=response_text))
                
                # Trim history: garder seulement les 2 derniers échanges
                self.history = self.history[-4:]  # 2 échanges x 2 messages
                
                return parsed
                
            except Exception as e:
                error_msg = str(e).lower()
                is_rate_limit = "too many requests" in error_msg or "rate limit" in error_msg or "429" in error_msg
                
                if is_rate_limit and attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)  # 10s, 20s, 40s, 80s, 160s
                    print(f"⚠ Rate limited (attempt {attempt + 1}/{max_retries}). Waiting {delay}s before retry...")
                    time.sleep(delay)
                    continue
                
                # Final attempt failed or non-rate-limit error
                print(f"⚠ LLM Error: {e}")
                return {
                    "thought": f"Error calling LLM: {str(e)}",
                    "action": "scroll",
                    "target": "down",
                    "raw_response": f"ERROR: {str(e)}",
                    "token_count": 0,
                    "input_preview": user_message[:500] if 'user_message' in dir() else ""
                }
    
    def get_history_length(self) -> int:
        """
        Get the current number of messages in history.
        
        Returns:
            Number of messages in the conversation history
        """
        return len(self.history)
    
    def reset_history(self):
        """
        Clear the conversation history.
        """
        self.history = []

    # ═══════════════════════════════════════════════════════════════
    # MCP — Playwright Model Context Protocol integration
    # ═══════════════════════════════════════════════════════════════

    def _build_mcp_task(self, start_url: str) -> str:
        """Compose the task description sent to the MCP-backed agent."""
        return TraceFormatter._build_mcp_task(self.user, self.scenario, start_url)

    def _strip_navbar_noise(self, raw: str) -> str:
        """Remove repeated navbar elements that appear on every page."""
        # Remove the tournament selector block.
        raw = re.sub(
            r'combobox "Tournament Select".*?(?=\n- |\Z)',
            '',
            raw,
            flags=re.DOTALL,
        )
        # Remove unread messages noise.
        raw = re.sub(
            r'link "Unread Messages".*?generic "Number of Unread.*?\n',
            '',
            raw,
            flags=re.DOTALL,
        )
        # Remove ad iframes.
        raw = re.sub(
            r'iframe \[ref=f\d+[^\]]*\].*?(?=\n- [a-z]|\Z)',
            '',
            raw,
            flags=re.DOTALL,
        )
        # Remove googleadservices links.
        raw = re.sub(
            r'- /url: https://www\.googleadservices\.com.*?\n',
            '',
            raw,
        )
        return raw

    # BROWSER USE INTEGRATION — START
    async def _launch_sandbox(self):
        """Launch Browser Use isolated session and expose CDP endpoint."""
        if not self.config.sandbox or not BROWSER_USE_AVAILABLE:
            return None, None

        try:
            browser_cfg = BrowserConfig(headless=self.config.headless)
            try:
                browser = Browser(config=browser_cfg)
            except TypeError:
                browser = Browser(browser_profile=browser_cfg)

            start_result = await browser.start()
            cdp_url = getattr(browser, "cdp_url", None)
            if not cdp_url and isinstance(start_result, dict):
                cdp_url = start_result.get("cdp_url")

            if not cdp_url:
                print("⚠ Browser Use sandbox started but no CDP endpoint was found. Falling back.")
                try:
                    await browser.stop()
                except Exception:
                    pass
                return None, None

            return browser, cdp_url
        except Exception as e:
            print(f"⚠ Browser Use sandbox launch failed: {e}. Falling back.")
            return None, None

    async def _capture_sandbox_screenshot(self, browser) -> Optional[str]:
        """Capture screenshot from Browser Use session as base64 string."""
        if browser is None:
            return None

        if hasattr(browser, "take_screenshot"):
            shot = await browser.take_screenshot(full_page=False)
            if isinstance(shot, bytes):
                return base64.b64encode(shot).decode("utf-8")
            if isinstance(shot, str):
                if shot.startswith("data:image"):
                    return shot.split(",", 1)[1]
                return shot

        if hasattr(browser, "get_browser_state_summary"):
            state = await browser.get_browser_state_summary(include_screenshot=True)
            screenshot = getattr(state, "screenshot", None)
            if screenshot:
                return screenshot

        return None
    # BROWSER USE INTEGRATION — END

    async def run_with_mcp(self, start_url: str) -> Dict[str, Any]:
        """
        ReAct agent loop: LLM decides each action, MCP executes it.

        Uses ``stdio_client`` + ``ClientSession`` to keep a single stable browser
        session across all steps.
        """
        import re as _re
        from datetime import date as _date, timedelta as _timedelta
        from urllib.parse import parse_qsl as _parse_qsl, urlencode as _urlencode, urlparse as _urlparse, urlunparse as _urlunparse
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from langchain_mcp_adapters.tools import load_mcp_tools

        # Extract site type for context-aware snapshot compression
        site_type = self.user.get("website_type", "other")

        def _next_weekend_dates_iso() -> tuple[str, str]:
            """Return next Saturday/Sunday ISO dates for Booking deterministic fallback."""
            today = _date.today()
            days_to_saturday = (5 - today.weekday()) % 7
            checkin = today + _timedelta(days=days_to_saturday)
            checkout = checkin + _timedelta(days=1)
            return checkin.isoformat(), checkout.isoformat()

        def _inject_booking_dates(url: str) -> str:
            """Inject checkin/checkout into a Booking URL while preserving existing query params."""
            if not url:
                return ""
            try:
                parsed = _urlparse(url)
                if "booking.com" not in (parsed.netloc or "").lower():
                    return ""
                query = dict(_parse_qsl(parsed.query, keep_blank_values=True))
                checkin, checkout = _next_weekend_dates_iso()
                query["checkin"] = checkin
                query["checkout"] = checkout
                query.setdefault("group_adults", "2")
                query.setdefault("no_rooms", "1")
                query.setdefault("group_children", "0")
                new_query = _urlencode(query, doseq=True)
                return _urlunparse(parsed._replace(query=new_query))
            except Exception:
                return ""

        # BROWSER USE INTEGRATION — START
        bu_browser, cdp_url = await self._launch_sandbox()

        async def _close_sandbox_if_needed() -> None:
            if bu_browser is not None:
                try:
                    if hasattr(bu_browser, "close"):
                        await bu_browser.close()
                    elif hasattr(bu_browser, "stop"):
                        await bu_browser.stop()
                except Exception:
                    pass
        # BROWSER USE INTEGRATION — END

        headless_args = ["--headless"] if self.config.headless else []

        print("\n" + "=" * 80)
        print("🚀 MCP ReAct SESSION STARTING")
        print("=" * 80)
        print(f"📍 Target URL: {start_url}")
        print(f"👤 Persona: {self.user.get('id', self.user.get('nom', 'Unknown'))}")
        print(f"🎯 Scenario: {self.scenario.get('name', 'Unknown') if self.scenario else 'None'}")
        
        # Confirm credential guidance without exposing secret values.
        if "LOGIN CREDENTIALS" in self.system_prompt:
            print("✅ LOGIN CREDENTIALS SECTION FOUND IN SYSTEM PROMPT")
        else:
            print("❌ WARNING: No LOGIN CREDENTIALS section in system prompt!")
        
        # GEMINI VISION — START
        if self._attach_observation_images:
            print(f"👁️  Vision mode ACTIVE — screenshots → "
                  f"{self.config.vision_model} ({self.config.vision_provider})")
        # GEMINI VISION — END
        else:
            if self.config.vision_enabled:
                print("ℹ Vision disabled — provider API key not set or sandbox inactive")
            else:
                print("ℹ Vision mode OFF (vision_enabled: false in config)")
        print()

        # ── Connect via stdio (keeps session alive) ────────────────
        print("🔌 Connecting to Playwright MCP Server...")
        # BROWSER USE INTEGRATION — START
        mcp_args = ["@playwright/mcp", "--cdp-endpoint", cdp_url] if cdp_url is not None else ["@playwright/mcp"] + headless_args
        # BROWSER USE INTEGRATION — END
        server_params = StdioServerParameters(
            command="npx",
            args=mcp_args,
        )

        async with stdio_client(server_params) as (read, write):
          async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)
            tools_dict = {t.name: t for t in tools}

            print(f"✓ Connected! {len(tools_dict)} tools available")
            for i, t in enumerate(tools, 1):
                print(f"  {i}. {t.name}: {t.description[:80]}...")
            print()

            tool_names = list(tools_dict.keys())

            # Expose the full Playwright MCP toolset to the LLM so it can
            # choose the right interaction primitive for the live UI state.
            useful_tools = tool_names
            tools_text = "\n".join(
                f"- {t.name}: {t.description[:80]}"
                for t in tools if t.name in useful_tools
            )

            objectif = self.scenario.get("objectif", "Complete the task")

            # ── Load site-specific strategy from registry ──────────────────────
            scenario_for_strategy = dict(self.scenario or {})
            if not scenario_for_strategy.get("max_steps"):
                try:
                    scenario_for_strategy["max_steps"] = int(getattr(self.config, "max_steps", 0) or 0)
                except (TypeError, ValueError):
                    scenario_for_strategy["max_steps"] = 0

            strategy_obj = get_strategy(start_url, self.user, scenario_for_strategy)

            # Get credentials from strategy (handles site-specific fallback)
            credentials = self._resolve_forced_credentials(strategy_obj.get_credentials())
            strategy = _redact_runtime_secrets(strategy_obj.build_strategy(start_url), credentials)
            site_rules = _redact_runtime_secrets(strategy_obj.get_site_rules(), credentials)

            # Extract persona traits for compression and guards
            vitesse = self.user.get("vitesse_navigation", "rapide")
            sensibilite = self.user.get("sensibilite_prix", "faible")
            tolerance = self.user.get("tolerance_erreurs", "haute")
            patience_sec = self.user.get("patience_attente_sec", 5)
            device = self.user.get("device", "desktop")
            persona_id = self.user.get("id", "unknown")
            runtime_profile = self._persona_runtime_profile(self.user)
            execution_policy = self._persona_execution_policy(self.user, runtime_profile, self.scenario)
            self._execution_policy = execution_policy

            # Define max_prod for snapshot compression
            max_prod = 3 if vitesse == "rapide" else None
            # Give content-heavy sites a larger observation budget.
            max_snapshot_chars = 16000 if strategy_obj.DEFAULT_MAX_STEPS >= 40 else 12000
            observation_max_chars = max(
                2500,
                int(os.getenv("PERSONA_OBSERVATION_MAX_CHARS", "6000")),
            )
            scroll_observation_max_chars = max(
                1500,
                int(os.getenv("PERSONA_SCROLL_OBSERVATION_MAX_CHARS", "3500")),
            )
            vision_every_n_steps = max(
                0,
                int(os.getenv("PERSONA_VISION_EVERY_N_STEPS", "4")),
            )

            # Initialize snapshot compressor
            compressor = SnapshotCompressor()

            # ── System prompt (MCP-specific format) ─────────────
            # Extract scenario guidance (avoiding old format instructions)
            scenario_title = ""
            scenario_desc_text = ""
            key_actions_text = ""
            success_criteria_text = ""

            if self.scenario:
                scenario_title = self.scenario.get('name', '')
                scenario_desc = self.scenario.get('description', '')
                key_actions = self.scenario.get('key_actions', [])
                success_criteria = self.scenario.get('success_criteria', [])

                if scenario_title or scenario_desc:
                    scenario_desc_text = f"SCENARIO: {scenario_title}\n{scenario_desc}\n"

                if key_actions:
                    required_actions = bool(
                        self.scenario.get("actions_are_required")
                        or str(self.scenario.get("source") or "").strip().lower() in {"user_actions", "manual_actions"}
                    )
                    if required_actions:
                        key_actions_text = (
                            "## REQUIRED SCENARIO ACTIONS:\n"
                            "Treat these as ordered checkpoints from the reviewed scenario. "
                            "Adapt selectors and visible labels to the live UI, but do not skip "
                            "persona-specific review, fast-path, recovery, or verification steps.\n"
                        )
                    else:
                        key_actions_text = "## STEP-BY-STEP GUIDANCE:\n"
                    for i, action in enumerate(key_actions, 1):
                        key_actions_text += f"{i}. {action}\n"
                    key_actions_text += "\n"

                if success_criteria:
                    success_criteria_text = "## SUCCESS CRITERIA:\n"
                    for criterion in success_criteria:
                        success_criteria_text += f"✓ {criterion}\n"
                    success_criteria_text += "\n"

            # Inject strategy into scenario for build_system_prompt compatibility
            if self.scenario:
                self.scenario["strategy"] = strategy

            credentials_guidance = self._build_credentials_guidance(credentials)
            system_msg = SystemMessage(content=build_execution_prompt(
                scenario_desc_text=scenario_desc_text,
                objectif=objectif,
                persona_id=persona_id,
                device=device,
                start_url=start_url,
                runtime_profile=runtime_profile,
                key_actions_text=key_actions_text,
                success_criteria_text=success_criteria_text,
                credentials_guidance=credentials_guidance,
                tools_text=tools_text,
                site_rules=site_rules,
                strategy=strategy,
                execution_policy=execution_policy,
            ))

            # ── ReAct loop ─────────────────────────────────────
            max_steps = strategy_obj.get_max_steps()
            if max_steps <= 0:
                max_steps = 30
            messages: List = [system_msg]
            steps_detail: List[Dict[str, Any]] = []
            _current_llm = self.llm
            _github_fallback_activated = False
            _use_observation_images = self._attach_observation_images
            invalid_format_streak = 0
            auth_surface_active = False
            auth_identity_advance_pending = False
            last_interaction_target: Optional[str] = None
            last_auth_snapshot_text = ""
            stale_refs: set[str] = set()
            open_combobox_trigger_ref: Optional[str] = None
            open_combobox_repeat_count = 0
            open_combobox_option_refs: set[str] = set()
            recent_combobox_trigger_ref: Optional[str] = None
            latest_page_observation_text = ""
            pending_required_field_label: Optional[str] = None
            pending_required_field_ref: Optional[str] = None
            builder_content_added_seen = False
            last_builder_palette_ref: Optional[str] = None
            last_builder_palette_label: str = ""
            builder_palette_inspection_pending = False
            completed_core_field_labels: set[str] = set()
            typed_field_values: Dict[str, Dict[str, str]] = {}
            publish_attempt_count = 0
            form_type_completed_seen = False
            pending_child_field_check_label: Optional[str] = None
            pending_child_field_check_attempts = 0
            grid_record_open_recovery_attempts = 0
            list_record_filter_recovery_attempts = 0

            goal_text = f"{objectif} {self.user.get('objectif', '')}".lower()
            objective_profile = self._objective_profile(goal_text)
            scenario_expectations = self._extract_scenario_expectations()
            scenario_strict = (self.scenario or {}).get("strict_done_validation")
            strict_done = bool(scenario_strict) if scenario_strict is not None else objective_profile["requires_strict_done"]
            # PARABANK — START
            if "parabank" in (start_url or "").lower():
                # ParaBank scenarios are banking flows, not cart/checkout flows.
                strict_done = False
            # PARABANK — END
            verification_state = self._init_verification_state(objective_profile["kind"])

            messages.append(HumanMessage(
                content=(
                    f"Begin at {start_url} and complete the objective.\n"
                    "Use the observation summaries to identify products, prices, and actionable refs."
                )
            ))

            # Running cheapest tracker for prudent buyer (updated after each scroll)
            cheapest_product: dict = {}  # {"name": ..., "price_value": float, "price_label": str, "ref": ...}

            # Track compressed snapshot content to detect unchanged pages after scroll
            _last_compressed = ""
            _booking_last_good_url = start_url if "booking.com" in (start_url or "").lower() else ""
            _booking_wrong_route_hits = 0
            _booking_destination_reclicks = 0
            _booking_flex_dates_clicks = 0

            step = 0
            while step < max_steps:
                print(f"\n{'=' * 80}")
                print(f"STEP {step + 1}/{max_steps}")
                print("=" * 80)

                # Per-step control flags used by Booking guards and recovery.
                _skip_tool_execution = False
                _precomputed_result_str = None
                _precomputed_result_for_llm = None

                # ── Anti-loop: detect repeated identical actions ──
                if len(steps_detail) >= 3:
                    last3 = [s.get("action") for s in steps_detail[-3:]]
                    if len(set(last3)) == 1 and last3[0] in ("browser_snapshot", "browser_press_key", "browser_evaluate"):
                        auth_loop_state = self._extract_auth_flow_state(last_auth_snapshot_text)
                        auth_identity_value_present = self._auth_identity_value_present(
                            last_auth_snapshot_text,
                            str(credentials.get("username") or "").strip(),
                        )
                        if (
                            auth_surface_active
                            and last3[0] == "browser_snapshot"
                            and auth_loop_state.get("has_identity_input")
                            and not auth_loop_state.get("has_password_input")
                            and auth_loop_state.get("continue_ref")
                            and auth_identity_value_present
                        ):
                            nudge = (
                                "AUTH LOOP WARNING: This is still the email/identity step. "
                                "Do not keep snapshotting for a hidden password field. "
                                f"Click the visible Next/Continue button ref={auth_loop_state.get('continue_ref')} now."
                            )
                        elif vitesse != "rapide" and last3[0] in ("browser_press_key", "browser_evaluate"):
                            # Prudent buyer scrolling: remind to take snapshot after each scroll
                            nudge = (
                                "REMINDER: After each browser_evaluate scroll, you MUST take a "
                                "browser_snapshot immediately to see the new products revealed. "
                                "Take browser_snapshot NOW, then check: did the PRODUCTS table grow? "
                                "If yes (new products appeared), scroll again → snapshot. "
                                "If no (same list as before), compare ALL prices and pick cheapest."
                            )
                        else:
                            nudge = (
                                f"WARNING: You repeated '{last3[0]}' 3 times with no progress. "
                                "Stop repeating. Read the OBSERVATION above — it contains product "
                                "names/prices and actionable refs. Pick the cheapest valid option "
                                "and click its details/add-to-cart ref with browser_click."
                            )
                        print(f"⚠️ Anti-loop nudge injected")
                        messages.append(HumanMessage(content=nudge))
                wait_limit = runtime_profile["consecutive_wait_limit"]
                if wait_limit > 0 and len(steps_detail) >= wait_limit:
                    recent_wait_actions = [s.get("action") for s in steps_detail[-wait_limit:]]
                    if recent_wait_actions.count("browser_wait_for") == wait_limit:
                        nudge = (
                            f"WARNING: You used browser_wait_for {wait_limit} times in a row. "
                            "Do not keep waiting unless a visible state change is clearly still in progress. "
                            "Use the latest observation to choose the next visible action instead of extending the wait loop."
                        )
                        print("âš ï¸ Anti-wait_for nudge injected")
                        messages.append(HumanMessage(content=nudge))
                if False and len(steps_detail) >= 2:
                    last2_errs = [s for s in steps_detail[-2:] if s.get("error")]
                    if len(last2_errs) == 2:
                        nudge = (
                            "WARNING: 2 consecutive errors. Make sure to include all 3 lines: "
                            "THOUGHT, ACTION, and ACTION_INPUT. ACTION_INPUT must be valid JSON."
                        )
                        messages.append(HumanMessage(content=nudge))
                if len(steps_detail) >= 2:
                    last2_actions = [s.get("action") for s in steps_detail[-2:]]
                    if last2_actions.count("browser_wait_for") == 2:
                        nudge = (
                            "WARNING: You used browser_wait_for twice in a row. STOP. "
                            "The OBSERVATION already contains the data you need. "
                            "Find the cheapest valid product from the latest observation and "
                            "browser_click the relevant ref — no extra waiting."
                        )
                        print("⚠️ Anti-wait_for nudge injected")
                        messages.append(HumanMessage(content=nudge))

                repeated_click_ref = self._extract_repeated_click_ref(steps_detail, window=3)
                if repeated_click_ref:
                    nudge = (
                        f"WARNING: You clicked the same ref {repeated_click_ref} repeatedly with no visible progress. "
                        "Do NOT click that ref again immediately. It may be the wrong control or a non-opening field. "
                        "Take browser_snapshot, identify a different visible ref, or if this is a combobox/button field, "
                        "click the trigger once and then inspect the newly visible options before choosing one."
                    )
                    print("⚠️ Repeated-click guard injected")
                    messages.append(HumanMessage(content=nudge))

                repeated_click_ref_loose = self._extract_repeated_click_ref_loose(steps_detail, window=4)
                if repeated_click_ref_loose and repeated_click_ref_loose != repeated_click_ref:
                    nudge = (
                        f"WARNING: You have clicked the same ref {repeated_click_ref_loose} many times in a row. "
                        "Assume this control is not advancing the workflow. Do NOT click it again immediately. "
                        "Take browser_snapshot and choose a different visible action or inspect nearby controls that actually change the page state."
                    )
                    print("âš ï¸ Loose repeated-click guard injected")
                    messages.append(HumanMessage(content=nudge))

                if len(steps_detail) >= 3:
                    recent_clicks = steps_detail[-3:]
                    if all(step_info.get("action") == "browser_click" for step_info in recent_clicks):
                        recent_inputs = [step_info.get("input") or {} for step_info in recent_clicks]
                        recent_previews = "\n".join(str(step_info.get("result_preview") or "") for step_info in recent_clicks).lower()
                        repeated_submit_ref = ""
                        if all(isinstance(inp, dict) for inp in recent_inputs):
                            refs = [str(inp.get("ref", "")) for inp in recent_inputs]
                            if refs and refs[0] and all(ref == refs[0] for ref in refs):
                                repeated_submit_ref = refs[0]
                        if (
                            repeated_submit_ref
                            and re.search(r"/(?:new|create|builder|edit)(?:/|\s|$)", recent_previews)
                            and re.search(r"\b(?:publish|submit)\b|\bsave\b", recent_previews)
                        ):
                            nudge = (
                                "WARNING: You are repeating the same finish action on the creation page with no visible success. "
                                "Do NOT click the publish/save button again immediately. "
                                "Take browser_snapshot and inspect the FORM CONTROLS section. Any required field (label ending in *) "
                                "that has no value=\"...\" (or shows value=\"Select an option\") is still empty — fill or select it before retrying. "
                                "If no confirmation appears after one more well-prepared attempt, navigate back to the list and verify whether the record was created."
                            )
                            print("Submit-loop guard injected")
                            messages.append(HumanMessage(content=nudge))

                if self._extract_creation_flow_oscillation(steps_detail, window=6):
                    nudge = (
                        "WARNING: You are oscillating between a list page and a creation/edit page with no progress. "
                        "If you already reached the creation page, stay there and work with the visible controls. "
                        "Do NOT click navigation/back/create actions again unless the current page clearly blocks progress. "
                        "Take browser_snapshot on the current page and continue from the visible FORM CONTROLS and BUTTONS."
                    )
                    print("âš ï¸ Creation-flow oscillation guard injected")
                    messages.append(HumanMessage(content=nudge))

                # Detect click/snapshot loops on the same ref (common with overlay blocks)
                if len(steps_detail) >= 4:
                    last4 = steps_detail[-4:]
                    actions4 = [s.get("action") for s in last4]
                    if actions4 == ["browser_click", "browser_snapshot", "browser_click", "browser_snapshot"]:
                        click_inputs = [last4[0].get("input") or {}, last4[2].get("input") or {}]
                        click_refs = []
                        for ci in click_inputs:
                            if isinstance(ci, dict):
                                click_refs.append(str(ci.get("ref", "")))
                            else:
                                click_refs.append("")

                        same_ref_loop = click_refs[0] and click_refs[0] == click_refs[1]
                        if same_ref_loop:
                            nudge = (
                                "WARNING: You are looping on the same click ref with no progress. "
                                "Do NOT click this ref again immediately. "
                                "First dismiss overlays (Escape / close button), then choose an alternative visible ref "
                                "or a different navigation path from the latest snapshot."
                            )
                            print("⚠️ Anti-click-loop nudge injected")
                            messages.append(HumanMessage(content=nudge))

                if len(steps_detail) >= 3:
                    last3 = steps_detail[-3:]
                    repeated_login_navigates = (
                        all(s.get("action") == "browser_navigate" for s in last3)
                        and all(self._looks_like_auth_surface(str(s.get("result_preview") or "")) for s in last3)
                    )
                    if repeated_login_navigates:
                        username = str(credentials.get("username") or "").strip()
                        auth_nudge = (
                            "WARNING: You are stuck re-navigating to the same authentication page. "
                            "Stop navigating. Use browser_snapshot on the current page, inspect the visible fields, "
                            "then continue the login flow from the current page."
                        )
                        if username:
                            auth_nudge += " Type __PERSONA_USERNAME__ in the username/email field."
                        print("⚠️ Auth-loop nudge injected")
                        messages.append(HumanMessage(content=auth_nudge))

                # ── Call LLM (with retry on rate-limit) ────────
                import asyncio as _asyncio
                print("🤖 Calling LLM...")
                ai_text = None
                error_msg = ""
                max_llm_retries = 5
                for _attempt in range(max_llm_retries):
                    try:
                        with langfuse_observation(
                            "llm.react_decision",
                            as_type="generation",
                            input={
                                "step": step + 1,
                                "attempt": _attempt + 1,
                                "message_count": len(messages),
                                "vision": _current_llm is self.vision_llm,
                            },
                            model=getattr(_current_llm, "model_name", None) or self.config.llm_model,
                        ) as generation_observation:
                            response = _current_llm.invoke(messages)
                            ai_text = response.content if hasattr(response, "content") else str(response)
                            ai_text = self._sanitize_react_output(ai_text)
                            _gen_provider = (
                                self.config.vision_provider
                                if _current_llm is self.vision_llm
                                else self.config.llm_provider
                            )
                            _gen_model = getattr(_current_llm, "model_name", None) or self.config.llm_model
                            # Must run inside the `with` block: exiting ends the
                            # Langfuse span, after which update()/usage is dropped.
                            record_generation_usage(
                                generation_observation,
                                response,
                                provider=_gen_provider,
                                model=_gen_model,
                                output=_short_observability_text(ai_text),
                            )
                        break  # success
                    except Exception as e:
                        error_msg = str(e)
                        error_msg_lower = error_msg.lower()
                        is_context_overflow = (
                            "413" in error_msg
                            or "tokens_limit_reached" in error_msg_lower
                            or "context size" in error_msg_lower
                            or "maximum context length" in error_msg_lower
                            or "exceeds the available context size" in error_msg_lower
                            or "too many tokens" in error_msg_lower
                        )
                        if is_context_overflow:
                            print(f"⚠ Context budget exceeded, compacting MCP history: {error_msg}")
                            messages = self._compact_mcp_messages(messages, system_msg)
                            _use_observation_images = False
                            self._last_screenshot = None
                            _current_llm = self.llm
                            if _attempt < max_llm_retries - 1:
                                continue
                            print(f"❌ Token limit exceeded after compaction: {error_msg}")
                            # BROWSER USE INTEGRATION — START
                            await _close_sandbox_if_needed()
                            # BROWSER USE INTEGRATION — END
                            return {
                                "status": "error",
                                "response": f"Token limit exceeded: {error_msg}",
                                "steps": step + 1,
                                "steps_detail": steps_detail,
                            }
                        is_rate_limit = (
                            "too many requests" in error_msg_lower
                            or "rate limit" in error_msg_lower
                            or "resource_exhausted" in error_msg_lower
                            or "429" in error_msg_lower
                            or "connection error" in error_msg_lower
                            or "connection refused" in error_msg_lower
                        )
                        if is_rate_limit:
                            # Try a one-time provider fallback when Gemini is throttled.
                            if (
                                not _github_fallback_activated
                                and self.config.llm_provider == "google"
                            ):
                                github_key = os.getenv("GITHUB_TOKEN")
                                if github_key:
                                    print("⚠ Gemini rate-limited — switching to GitHub Models fallback")
                                    _current_llm = ChatOpenAI(
                                        model="openai/gpt-4o-mini",
                                        base_url="https://models.github.ai/inference",
                                        api_key=github_key,
                                        temperature=self.config.llm_temperature,
                                        max_tokens=self.config.llm_max_tokens,
                                    )
                                    # Keep fallback for both text and vision turns
                                    # so the loop never switches back to rate-limited Gemini.
                                    self.llm = _current_llm
                                    self.vision_llm = _current_llm
                                    _use_observation_images = False
                                    self._last_screenshot = None
                                    _github_fallback_activated = True
                                    continue

                            # Do not sleep on the final retry.
                            if _attempt < max_llm_retries - 1:
                                wait = 10 * (_attempt + 1)
                                print(
                                    f"⏳ Rate limited (attempt {_attempt + 1}/{max_llm_retries}). "
                                    f"Waiting {wait}s..."
                                )
                            else:
                                continue
                            try:
                                await _asyncio.sleep(wait)
                            except (asyncio.CancelledError, Exception):
                                print("❌ MCP session cancelled during rate-limit wait — aborting")
                                # BROWSER USE INTEGRATION — START
                                await _close_sandbox_if_needed()
                                # BROWSER USE INTEGRATION — END
                                return {
                                    "status": "error",
                                    "response": "MCP session timed out during rate limit wait",
                                    "steps": step + 1,
                                    "steps_detail": steps_detail,
                                }
                            continue
                        # Other error — don't retry
                        print(f"❌ LLM error: {error_msg}")
                        break

                if ai_text is None:
                    if (
                        "too many requests" in error_msg.lower()
                        or "rate limit" in error_msg.lower()
                        or "resource_exhausted" in error_msg.lower()
                        or "429" in error_msg
                    ):
                        print(f"❌ Rate limit exhausted after {max_llm_retries} retries — aborting run")
                        # BROWSER USE INTEGRATION — START
                        await _close_sandbox_if_needed()
                        # BROWSER USE INTEGRATION — END
                        return {
                            "status": "error",
                            "response": f"Rate limit exhausted: {error_msg}",
                            "steps": step + 1,
                            "steps_detail": steps_detail,
                        }
                    steps_detail.append({"step": step + 1, "error": error_msg})
                    messages.append(AIMessage(content="THOUGHT: Error occurred\nACTION: none"))
                    messages.append(HumanMessage(
                        content=f"ERROR: {error_msg}. Try a different approach."
                    ))
                    continue

                print(f"📥 LLM response received ({len(ai_text or '')} chars)")
                messages.append(AIMessage(content=ai_text))

                # ── Parse ACTION and ACTION_INPUT ──────────────
                action_name, action_input = self._extract_first_action(ai_text, tool_names)

                # ── Check for DONE ─────────────────────────────
                completion_signal = any(
                    phrase in ai_text.lower()
                    for phrase in (
                        "done",
                        "completed",
                        "completed successfully",
                        "finished",
                        "task is complete",
                        "task has been completed",
                        "no further actions are required",
                        "no further action is required",
                    )
                )
                passive_completion_action = action_name in (
                    "browser_close",
                    "browser_snapshot",
                    None,
                    "DONE",
                    "None",
                    "none",
                )
                if completion_signal and (not action_name or passive_completion_action):
                    strict_done_passed = self._update_objective_verification(
                        verification_state,
                        result_str="",
                        result_for_llm="",
                        action_name=action_name,
                        action_input=action_input,
                    )
                    profile_kind = verification_state.get("profile_kind")
                    must_verify_completion = profile_kind in ("create", "login", "purchase")
                    if must_verify_completion and not strict_done_passed:
                        if profile_kind == "create":
                            missing = [
                                label for label, passed in [
                                    ("reach a creation/editor surface", verification_state.get("creation_surface_seen")),
                                    ("enter meaningful required inputs", verification_state.get("meaningful_input_seen")),
                                    ("attempt a visible save/publish/submit action", verification_state.get("submit_action_seen")),
                                    ("observe post-submit evidence", verification_state.get("post_submit_evidence_seen")),
                                ] if not passed
                            ]
                            msg = (
                                "DONE rejected. Missing create-flow completion evidence: "
                                + ", ".join(missing)
                                + ". Continue until the creation flow shows real completion evidence."
                            )
                            requirements = self._create_post_submit_requirements(verification_state)
                            if requirements.get("required") and not verification_state.get("post_submit_evidence_seen"):
                                required_checks = []
                                if requirements.get("requires_saved_record"):
                                    required_checks.append("the saved record is visible after submission")
                                if requirements.get("detail_verification_required"):
                                    required_checks.append("the saved record detail page is opened and inspected")
                                for item in requirements.get("field_checks") or []:
                                    label = str(item.get("label") or "").strip()
                                    value = str(item.get("value") or "").strip()
                                    if label and value:
                                        required_checks.append(f"{label} = {value}")
                                    elif label:
                                        required_checks.append(label)
                                msg += " Scenario-specific verification still required: " + "; ".join(required_checks) + "."
                        elif profile_kind == "login":
                            missing = []
                            if not verification_state.get("auth_surface_seen"):
                                missing.append("encounter login/auth surface")
                            if not verification_state.get("post_auth_state_seen"):
                                missing.append("observe authenticated post-login state")
                            msg = (
                                "DONE rejected. Missing login completion evidence: "
                                + ", ".join(missing)
                                + ". Continue until login clearly transitions into an authenticated workflow."
                            )
                        else:
                            missing = []
                            if not verification_state.get("cart_page_seen"):
                                missing.append("visit cart page")
                            if not (verification_state.get("added_to_cart_seen") or verification_state.get("cart_item_seen")):
                                missing.append("cart success evidence")
                            msg = (
                                "DONE rejected. Missing purchase completion evidence: "
                                + ", ".join(missing)
                                + ". Continue with tools: navigate/click to cart and verify item presence before DONE."
                            )
                        print(f"⚠ {msg}")
                        steps_detail.append({
                            "step": step + 1,
                            "thought": ai_text,
                            "action": "DONE_REJECTED",
                            "strict_validation": verification_state.copy(),
                            "reason": msg,
                        })
                        messages.append(HumanMessage(content=msg))
                        continue

                    print("✅ Agent says DONE!")
                    steps_detail.append({
                        "step": step + 1,
                        "thought": ai_text,
                        "action": "DONE",
                        "strict_validation": verification_state.copy(),
                    })
                    # ── Close browser cleanly on DONE ──────────
                    if "browser_close" in tools_dict:
                        print("🔒 Closing browser...")
                        try:
                            await tools_dict["browser_close"].ainvoke({})
                        except Exception:
                            pass
                    # BROWSER USE INTEGRATION — START
                    await _close_sandbox_if_needed()
                    # BROWSER USE INTEGRATION — END
                    return {
                        "status": "completed",
                        "response": ai_text,
                        "steps": step + 1,
                        "steps_detail": steps_detail,
                    }

                if not action_name and "browser_snapshot" in tools_dict:
                    action_name = "browser_snapshot"
                    action_input = {}
                    ai_text = (
                        str(ai_text or "").rstrip()
                        + "\n\nAUTO ACTION RECOVERY: Model omitted a valid ACTION, so a browser_snapshot was used to refresh context."
                    )

                if not action_name or action_name not in tools_dict:
                    msg = (
                        f"Invalid or unknown action '{action_name}'. "
                        f"Available tools: {tool_names}. "
                        "Remember: to scroll use browser_evaluate with function () => window.scrollBy(0, 3000). "
                        "CRITICAL: browser_evaluate ONLY accepts {\"function\": \"...\"} parameter. "
                        "NEVER use \"script\", \"expr\", \"expression\", or any other parameter name."
                    )
                    print(f"⚠️ {msg}")
                    invalid_format_streak += 1
                    messages.append(HumanMessage(content=msg))
                    messages.append(HumanMessage(content=(
                        "FORMAT ENFORCEMENT: Reply with exactly:\n"
                        "THOUGHT: <short reasoning>\n"
                        "ACTION: <one tool name exactly from the list>\n"
                        "ACTION_INPUT: <valid JSON object>\n"
                        "Do not add extra tags or punctuation after tool names."
                    )))
                    steps_detail.append({
                        "step": step + 1, "error": msg, "raw": ai_text
                    })

                    # Auto-refresh context after 2 invalid responses
                    if invalid_format_streak == 2:
                        print("🔄 Auto-refreshing context with browser_snapshot after 2 invalid responses...")
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            compressed = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            )
                            compressed = _cap_text(
                                _redact_runtime_secrets(compressed, credentials),
                                observation_max_chars,
                                "observation truncated",
                            )
                            observation_text = f"OBSERVATION (auto browser_snapshot):\n{compressed}\n\nNext?"
                            # Disable vision after invalid responses to avoid model confusion
                            messages.append(HumanMessage(content=observation_text))
                            _current_llm = self.llm  # Switch to text-only LLM
                            _use_observation_images = False
                            self._last_screenshot = None
                            steps_detail.append({
                                "step": step + 1,
                                "action": "auto_browser_snapshot",
                                "reason": "Context refresh after invalid responses - vision disabled",
                            })
                        except Exception as e:
                            print(f"⚠ Auto-snapshot failed: {e}")

                    if invalid_format_streak >= 8:
                        print("❌ Too many invalid ReAct outputs in a row — aborting")
                        await _close_sandbox_if_needed()
                        return {
                            "status": "error",
                            "response": "Too many invalid ReAct responses from model",
                            "steps": step,
                            "steps_detail": steps_detail,
                        }
                    continue

                invalid_format_streak = 0

                # ── Validate browser_evaluate parameters ───────
                if action_name == "browser_evaluate":
                    invalid_params = {"script", "expr", "expression", "code"}
                    if isinstance(action_input, dict):
                        invalid_used = [p for p in invalid_params if p in action_input]
                        if invalid_used or "function" not in action_input:
                            error_msg = (
                                f"❌ INVALID browser_evaluate parameters: {action_input}\n"
                                f"CRITICAL: browser_evaluate ONLY accepts {{\"function\": \"() => ...\"}}\n"
                                f"Invalid parameters used: {invalid_used}\n"
                                f"NEVER use: 'script', 'expr', 'expression', 'code'\n"
                                f"CORRECT FORMAT: browser_evaluate {{\"function\": \"() => window.scrollBy(0, 3000)\"}}"
                            )
                            print(f"⚠️ {error_msg}")
                            messages.append(HumanMessage(content=error_msg))
                            invalid_format_streak += 1
                            continue

                        # Booking hard rule: browser_evaluate is scroll-only.
                        eval_fn = str(action_input.get("function") or "")
                        if "booking.com" in (start_url or "").lower() and ("scrollBy" not in eval_fn and "scrollTo" not in eval_fn):
                            error_msg = (
                                "BOOKING SAFETY: browser_evaluate is scroll-only in Booking runs. "
                                "Use visible interactions with refs for destination/date selection.\n"
                                "Allowed: browser_evaluate {\"function\": \"() => window.scrollBy(0, 3000)\"}\n"
                                "Not allowed: JS date clicks, DOM queries, direct form manipulation."
                            )
                            print(f"⚠️ {error_msg}")
                            messages.append(HumanMessage(content=error_msg))
                            invalid_format_streak += 1
                            continue

                # Normalize visible-action aliases emitted by the model.
                action_aliases = {
                    "browser_back": "browser_navigate_back",
                    "browser_type_visible": "browser_type",
                }
                if action_name in action_aliases:
                    action_name = action_aliases[action_name]

                # ── Execute MCP tool ───────────────────────────
                # Normalize common schema mismatches from model outputs.
                if action_name in ("browser_click", "browser_type", "browser_select_option") and isinstance(action_input, dict):
                    if "target" not in action_input and "ref" in action_input:
                        action_input["target"] = action_input["ref"]
                    if "target" not in action_input and "selector" in action_input:
                        action_input["target"] = action_input["selector"]
                    if "ref" not in action_input and isinstance(action_input.get("target"), str):
                        action_input["ref"] = action_input["target"]

                current_ref = ""
                clicked_combobox_option = False
                current_label_raw = ""
                if isinstance(action_input, dict):
                    current_ref = str(
                        action_input.get("ref") or action_input.get("target") or action_input.get("selector") or ""
                    ).strip()
                if current_ref and latest_page_observation_text:
                    ref_labels = self._extract_visible_ref_labels(latest_page_observation_text)
                    current_label_raw = ref_labels.get(current_ref, "")

                    if action_name == "browser_type":
                        expected_text = self._scenario_expected_text_for_label(current_label_raw, scenario_expectations)
                        current_text = str(action_input.get("text") or "")
                        if expected_text and current_text != expected_text:
                            print(
                                "🧭 Scenario text guard: forcing exact scenario text "
                                f"'{expected_text}' for '{current_label_raw}'"
                            )
                            action_input["text"] = expected_text

                    elif action_name == "browser_select_option":
                        expected_value = self._scenario_expected_option_for_label(current_label_raw, scenario_expectations)
                        raw_values = action_input.get("values") if isinstance(action_input.get("values"), list) else []
                        current_value = str(raw_values[0]).strip() if raw_values else ""
                        if expected_value and current_value != expected_value:
                            print(
                                "🧭 Scenario option guard: forcing exact scenario option "
                                f"'{expected_value}' for '{current_label_raw}'"
                            )
                            action_input["values"] = [expected_value]

                    elif action_name == "browser_click":
                        expected_builder = scenario_expectations.get("builder_component", "")
                        expected_submit = scenario_expectations.get("submit_action", "")
                        create_flow_expected = objective_profile["kind"] == "create"
                        current_url_hint = self._extract_page_url(latest_page_observation_text or "")
                        on_collection_list = ActionExecutor._looks_like_collection_url(current_url_hint)
                        if (
                            create_flow_expected
                            and on_collection_list
                            and self._contains_term(thought_lower, "create")
                            and not self._contains_term(current_label_raw, "create")
                        ):
                            matching_ref = next(
                                (
                                    ref for ref, label in ref_labels.items()
                                    if self._contains_term(label, "create")
                                ),
                                "",
                            )
                            if matching_ref:
                                print(
                                    "🧭 Create-flow click guard: redirecting click from "
                                    f"'{current_label_raw or current_ref}' to visible create action"
                                )
                                action_input["ref"] = matching_ref
                                action_input["target"] = matching_ref
                                current_ref = matching_ref
                                current_label_raw = ref_labels.get(matching_ref, current_label_raw)
                        if (
                            expected_builder
                            and self._looks_like_builder_palette_label(current_label_raw)
                            and not builder_content_added_seen
                            and self._normalize_visible_option_label(expected_builder)
                            not in self._normalize_visible_option_label(current_label_raw)
                        ):
                            matching_ref = self._find_visible_ref_by_label(ref_labels, expected_builder)
                            if matching_ref:
                                print(
                                    "🧭 Builder label guard: redirecting click from "
                                    f"'{current_label_raw}' to scenario component '{expected_builder}'"
                                )
                                action_input["ref"] = matching_ref
                                action_input["target"] = matching_ref
                                current_ref = matching_ref
                                current_label_raw = ref_labels.get(matching_ref, current_label_raw)
                        elif (
                            expected_submit
                            and current_label_raw
                            and "save" in str(ai_text or "").lower()
                            and self._normalize_visible_option_label(expected_submit)
                            not in self._normalize_visible_option_label(current_label_raw)
                        ):
                            matching_ref = self._find_visible_ref_by_label(ref_labels, expected_submit)
                            if matching_ref:
                                print(
                                    "🧭 Submit label guard: redirecting click from "
                                    f"'{current_label_raw}' to scenario action '{expected_submit}'"
                                )
                                action_input["ref"] = matching_ref
                                action_input["target"] = matching_ref
                                current_ref = matching_ref
                                current_label_raw = ref_labels.get(matching_ref, current_label_raw)

                if strict_done and verification_state.get("profile_kind") == "create":
                    pending_requirements = self._create_post_submit_requirements(verification_state)
                    if verification_state.get("created_record_name") and not pending_requirements.get("record_name"):
                        pending_requirements = dict(pending_requirements)
                        pending_requirements["record_name"] = verification_state.get("created_record_name", "")
                    post_submit_pending = bool(
                        pending_requirements.get("required")
                        and verification_state.get("submit_action_seen")
                        and not verification_state.get("post_submit_evidence_seen")
                    )
                    label_norm = self._normalize_visible_option_label(current_label_raw)
                    blocked_after_submit = action_name == "browser_close"
                    if action_name == "browser_click" and label_norm:
                        blocked_after_submit = blocked_after_submit or bool(re.search(
                            r"\b(create|new|save|submit|publish)\b",
                            label_norm,
                        ))
                        if pending_requirements.get("detail_verification_required"):
                            blocked_after_submit = blocked_after_submit or bool(re.search(
                                r"\b(back|cancel|close|home|list)\b",
                                label_norm,
                            ))
                    if post_submit_pending and blocked_after_submit:
                        msg = (
                            "POST-SAVE ACTION BLOCKED: verification is still pending, so do not close the browser "
                            "or leave the detail/edit inspection before the required saved values are visible. "
                            "Use browser_snapshot, search/filter for the saved record, or open a visible View/details/Edit action instead."
                        )
                        print(f"⚠ {msg}")
                        messages.append(HumanMessage(content=msg + self._create_post_submit_guidance(pending_requirements)))
                        steps_detail.append({
                            "step": step + 1,
                            "thought": ai_text,
                            "action": "POST_SAVE_ACTION_BLOCKED",
                            "blocked_action": action_name,
                            "input": action_input,
                            "reason": msg,
                        })
                        continue

                if not _skip_tool_execution and latest_page_observation_text:
                    if self._builder_content_added_markers(latest_page_observation_text):
                        builder_content_added_seen = True

                if (
                    not _skip_tool_execution
                    and action_name == "browser_select_option"
                    and current_ref
                    and not open_combobox_option_refs
                ):
                    ref_labels = self._extract_visible_ref_labels(latest_page_observation_text or "")
                    current_label = ref_labels.get(current_ref, "")
                    if not current_label:
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            latest_page_observation_text = snap_str
                            _precomputed_result_str = snap_str
                            refreshed_labels = self._extract_visible_ref_labels(snap_str)
                            refreshed_label = refreshed_labels.get(current_ref, "")
                            guidance = (
                                "\n\nPRE-SELECT SNAPSHOT GATE: Refresh the page state before using browser_select_option. "
                                "Only select from a native <select> or from currently visible combobox options."
                            )
                            if refreshed_label:
                                guidance += f" Ref {current_ref} is labeled '{refreshed_label}'."
                            else:
                                guidance += (
                                    f" Ref {current_ref} is not grounded in the latest snapshot yet. "
                                    "Use a fresh visible ref from the current page state before selecting."
                                )
                            _precomputed_result_for_llm = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            ) + guidance
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"⚠ Pre-select snapshot gate failed: {e}")

                if (
                    not _skip_tool_execution
                    and action_name == "browser_select_option"
                    and current_ref
                    and latest_page_observation_text
                ):
                    ref_labels = self._extract_visible_ref_labels(latest_page_observation_text)
                    current_label = ref_labels.get(current_ref, "")
                    expected_visible_option = self._scenario_expected_option_for_label(current_label, scenario_expectations)
                    requested_values: List[str] = []
                    if isinstance(action_input, dict):
                        raw_values = action_input.get("values") or []
                        if isinstance(raw_values, list):
                            requested_values = [str(v).strip() for v in raw_values if str(v).strip()]
                    requested_builder_like_value = any(
                        self._looks_like_builder_palette_label(value) for value in requested_values
                    )
                    # Fire the auto-commit guard for ANY browser_select_option call when the
                    # target is a visible labeled control. The decision of WHICH option to
                    # pick is the LLM's, conveyed via action_input["values"]. The agent's
                    # job is purely the mechanism: open trigger -> match label -> commit.
                    is_labeled_form_control = bool(re.search(
                        r'(?:textbox|combobox)\s+"' + re.escape(current_label) + r'"',
                        latest_page_observation_text,
                        flags=re.IGNORECASE,
                    )) if current_label else False
                    if (
                        not open_combobox_option_refs
                        and is_labeled_form_control
                        and (not expected_visible_option or requested_builder_like_value)
                    ):
                        print(
                            f"🔁 Combobox auto-commit guard: opening '{current_label}' "
                            "and attempting to commit requested option"
                        )
                        trigger_ref = str(current_ref)
                        auto_open_succeeded = False
                        if "browser_click" in tools_dict:
                            try:
                                await tools_dict["browser_click"].ainvoke({"ref": trigger_ref, "target": trigger_ref})
                                await asyncio.sleep(0.4)
                                snap_after_open = await session.call_tool("browser_snapshot", {})
                                snap_text = str(snap_after_open)

                                # Parse options preserving DOM order so we can match by label
                                ordered_options: List[tuple] = []
                                _seen_refs: set = set()
                                for m in re.finditer(
                                    r'option\s+"([^"]+)"\s+ref=(e\d+)|option\s+"([^"]+)"[^\n]*?\[ref=(e\d+)\]',
                                    snap_text,
                                    flags=re.IGNORECASE,
                                ):
                                    opt_label = (m.group(1) or m.group(3) or "").strip()
                                    opt_ref = (m.group(2) or m.group(4) or "").strip()
                                    if opt_label and opt_ref and opt_ref != trigger_ref and opt_ref not in _seen_refs:
                                        ordered_options.append((opt_label, opt_ref))
                                        _seen_refs.add(opt_ref)
                                option_refs = {ref for _, ref in ordered_options}

                                if option_refs:
                                    open_combobox_trigger_ref = trigger_ref
                                    open_combobox_repeat_count = 0
                                    open_combobox_option_refs = option_refs
                                    latest_page_observation_text = snap_text
                                    _precomputed_result_str = snap_text

                                    # Try to commit the desired option without involving the LLM.
                                    # Step 1: match a requested value to a visible option label.
                                    matched_label = ""
                                    matched_ref = ""
                                    matched_index = -1
                                    norm = self._normalize_visible_option_label
                                    for desired in requested_values:
                                        norm_desired = norm(desired)
                                        if not norm_desired:
                                            continue
                                        for i, (opt_label, opt_ref) in enumerate(ordered_options):
                                            norm_label = norm(opt_label)
                                            if (
                                                norm_label == norm_desired
                                                or (norm_label and norm_label in norm_desired)
                                                or (norm_label and norm_desired in norm_label)
                                            ):
                                                matched_label = opt_label
                                                matched_ref = opt_ref
                                                matched_index = i
                                                break
                                        if matched_ref:
                                            break

                                    committed_label = ""
                                    final_snap_text = snap_text

                                    def _trigger_has_value(text: str, value: str) -> bool:
                                        pattern = (
                                            r'(?:textbox|combobox)\s+"'
                                            + re.escape(current_label)
                                            + r'"[^\n]*?value="'
                                            + re.escape(value)
                                            + r'"'
                                        )
                                        return bool(re.search(pattern, text, flags=re.IGNORECASE))

                                    if matched_ref:
                                        # Attempt 1: direct click on the matched option ref.
                                        try:
                                            await tools_dict["browser_click"].ainvoke(
                                                {"ref": matched_ref, "target": matched_ref}
                                            )
                                            await asyncio.sleep(0.35)
                                            snap_verify = await session.call_tool("browser_snapshot", {})
                                            verify_text = str(snap_verify)
                                            if _trigger_has_value(verify_text, matched_label):
                                                committed_label = matched_label
                                                final_snap_text = verify_text
                                        except Exception as click_err:
                                            print(f"⚠ Combobox option click failed: {click_err}")

                                        # Attempt 2: type-ahead — narrow to the smallest unique prefix
                                        # of the desired label, then Enter. Works for any Radix Select
                                        # that supports keyboard type-ahead.
                                        if not committed_label and "browser_press_key" in tools_dict:
                                            try:
                                                prefix = matched_label
                                                for plen in range(1, len(matched_label) + 1):
                                                    candidate = matched_label[:plen].lower()
                                                    matches = [
                                                        lbl for lbl, _ in ordered_options
                                                        if lbl.lower().startswith(candidate)
                                                    ]
                                                    if len(matches) == 1:
                                                        prefix = matched_label[:plen]
                                                        break
                                                for ch in prefix:
                                                    await tools_dict["browser_press_key"].ainvoke({"key": ch})
                                                    await asyncio.sleep(0.04)
                                                await tools_dict["browser_press_key"].ainvoke({"key": "Enter"})
                                                await asyncio.sleep(0.35)
                                                snap_after_kb = await session.call_tool("browser_snapshot", {})
                                                snap_text_kb = str(snap_after_kb)
                                                if _trigger_has_value(snap_text_kb, matched_label):
                                                    committed_label = matched_label
                                                    final_snap_text = snap_text_kb
                                            except Exception as kb_err:
                                                print(f"⚠ Combobox type-ahead fallback failed: {kb_err}")

                                    visible_labels = self._extract_visible_ref_labels(final_snap_text)
                                    option_listing = ", ".join(
                                        f"{opt_ref} ({opt_label})"
                                        for opt_label, opt_ref in ordered_options
                                    )
                                    desired_text = (
                                        ", ".join(requested_values) if requested_values else "the desired option"
                                    )

                                    if committed_label:
                                        # Selection committed — clear the open-combobox state since the
                                        # dropdown is closed and refs may have shifted.
                                        open_combobox_trigger_ref = None
                                        open_combobox_option_refs = set()
                                        latest_page_observation_text = final_snap_text
                                        _precomputed_result_str = final_snap_text
                                        _precomputed_result_for_llm = compressor.compress(
                                            final_snap_text,
                                            site_type=site_type,
                                            max_chars=max_snapshot_chars,
                                            max_products=max_prod,
                                        ) + (
                                            "\n\nCOMBOBOX COMMITTED ✓: "
                                            f"'{current_label}' now has value=\"{committed_label}\". "
                                            "Use fresh refs from this snapshot for the next action; the previous trigger ref may have shifted."
                                        )
                                    else:
                                        _precomputed_result_for_llm = compressor.compress(
                                            final_snap_text,
                                            site_type=site_type,
                                            max_chars=max_snapshot_chars,
                                            max_products=max_prod,
                                        ) + (
                                            "\n\nCOMBOBOX OPEN ✓: "
                                            f"trigger '{current_label}' (ref {trigger_ref}) opened automatically. "
                                            f"Auto-commit could not match {desired_text} to any visible option. "
                                            f"Click the correct option from: {option_listing}. "
                                            "Do NOT click the trigger again. Do NOT retry browser_select_option."
                                        )
                                    _skip_tool_execution = True
                                    auto_open_succeeded = True
                            except Exception as auto_open_err:
                                print(f"⚠ Combobox auto-open failed: {auto_open_err}")
                        if not auto_open_succeeded:
                            action_name = "browser_click"
                            action_input = {"ref": current_ref, "target": current_ref}
                            current_label_raw = current_label
                            current_ref = str(current_ref)

                # Auto-clear pending required-field state when the field already has a
                # value in the latest snapshot. Keeps the gate honest regardless of how
                # the value was committed (mouse click, keyboard Enter, paste, etc.).
                if pending_required_field_label and latest_page_observation_text:
                    _pending_filled = re.search(
                        r'(?:textbox|combobox)\s+"'
                        + re.escape(pending_required_field_label)
                        + r'"\s+ref=e\d+\s+value="(?!Select an option")[^"]+"',
                        latest_page_observation_text,
                    )
                    if _pending_filled:
                        print(
                            f"✅ Auto-clearing pending required field "
                            f"'{pending_required_field_label}' (now filled)"
                        )
                        pending_required_field_label = None
                        pending_required_field_ref = None
                        pending_child_field_check_label = None
                        pending_child_field_check_attempts = 0

                if (
                    not _skip_tool_execution
                    and action_name == "browser_select_option"
                    and open_combobox_option_refs
                ):
                    ref_labels = self._extract_visible_ref_labels(latest_page_observation_text)
                    desired_values = []
                    if isinstance(action_input, dict):
                        raw_values = action_input.get("values") or []
                        if isinstance(raw_values, list):
                            desired_values = [str(v).strip() for v in raw_values if str(v).strip()]

                    matching_option_ref = ""
                    normalized_visible_options = {
                        ref: self._normalize_visible_option_label(label)
                        for ref, label in ref_labels.items()
                        if ref in open_combobox_option_refs
                    }
                    for value in desired_values:
                        normalized_value = self._normalize_visible_option_label(value)
                        for ref, label in ref_labels.items():
                            if ref in open_combobox_option_refs and normalized_value == self._normalize_visible_option_label(label):
                                matching_option_ref = ref
                                break
                        if not matching_option_ref and normalized_value:
                            for ref, normalized_label in normalized_visible_options.items():
                                if (
                                    normalized_label
                                    and (
                                        normalized_label in normalized_value
                                        or normalized_value in normalized_label
                                    )
                                ):
                                    matching_option_ref = ref
                                    break
                        if matching_option_ref:
                            break

                    if current_ref in open_combobox_option_refs:
                        print(f"🔁 Rewriting browser_select_option on option ref {current_ref} to browser_click")
                        action_name = "browser_click"
                        action_input = {"ref": current_ref, "target": current_ref}
                        current_ref = str(current_ref)
                    elif matching_option_ref:
                        print(
                            "🔁 Rewriting custom combobox select_option to click visible option "
                            f"{matching_option_ref}"
                        )
                        action_name = "browser_click"
                        action_input = {"ref": matching_option_ref, "target": matching_option_ref}
                        current_ref = matching_option_ref

                if (
                    not _skip_tool_execution
                    and open_combobox_option_refs
                    and action_name in ("browser_click", "browser_type", "browser_select_option", "browser_navigate", "browser_navigate_back", "browser_wait_for", "browser_evaluate")
                ):
                    choosing_visible_option = (
                        action_name == "browser_click" and current_ref in open_combobox_option_refs
                    ) or (
                        action_name == "browser_select_option" and current_ref in open_combobox_option_refs
                    )
                    safe_refresh = action_name == "browser_snapshot"
                    if not choosing_visible_option and not safe_refresh:
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            latest_page_observation_text = snap_str
                            _precomputed_result_str = snap_str
                            visible_option_labels = self._extract_visible_ref_labels(snap_str)
                            visible_option_choices = [
                                f"{ref} ({label})"
                                for ref, label in visible_option_labels.items()
                                if ref in open_combobox_option_refs
                            ]
                            guidance = (
                                "\n\nOPEN COMBOBOX GATE: A dropdown is currently open. "
                                "Do NOT click unrelated controls, publish, navigate away, or type into fields until you choose one of the visible option refs."
                            )
                            if visible_option_choices:
                                guidance += " Choose one of these options next: " + ", ".join(visible_option_choices[:4]) + "."
                            guidance += " If the originally desired option is not present, choose only a visible supported option."
                            _precomputed_result_for_llm = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            ) + guidance
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"⚠ Open combobox gate snapshot failed: {e}")

                if not _skip_tool_execution and action_name == "browser_click" and current_ref and latest_page_observation_text:
                    ref_labels = self._extract_visible_ref_labels(latest_page_observation_text)
                    current_label = ref_labels.get(current_ref, "").lower()
                    thought_lower = (ai_text or "").lower()
                    current_label_raw = ref_labels.get(current_ref, "")

                    if self._looks_like_builder_palette_label(current_label_raw):
                        last_builder_palette_ref = current_ref
                        last_builder_palette_label = current_label_raw
                        builder_palette_inspection_pending = True
                        publish_attempt_count = 0

                    if (
                        self._looks_like_publish_label(current_label_raw)
                        and builder_palette_inspection_pending
                        and not builder_content_added_seen
                    ):
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            latest_page_observation_text = snap_str
                            _precomputed_result_str = snap_str
                            post_add_markers = self._builder_content_added_markers(snap_str)
                            if post_add_markers:
                                builder_content_added_seen = True
                                builder_palette_inspection_pending = False
                                _precomputed_result_for_llm = compressor.compress(
                                    snap_str,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                ) + (
                                    "\n\nBUILDER RECHECK: Builder item controls are now visible after the previous palette action: "
                                    + ", ".join(post_add_markers)
                                    + ". Continue with any remaining required fields before publishing."
                                )
                            else:
                                _precomputed_result_for_llm = compressor.compress(
                                    snap_str,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                ) + (
                                    "\n\nPUBLISH GATE: A builder palette control was clicked recently, but no added builder item is confirmed yet. "
                                    f"Do NOT publish now. Inspect the updated builder state first and do not type into the palette card"
                                    + (f" '{last_builder_palette_label}'." if last_builder_palette_label else ".")
                                )
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"⚠ Publish gate snapshot failed: {e}")


                    if (
                        not _skip_tool_execution
                        and self._looks_like_publish_label(current_label_raw)
                        and publish_attempt_count >= 1
                    ):
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            latest_page_observation_text = snap_str
                            _precomputed_result_str = snap_str
                            _precomputed_result_for_llm = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            ) + (
                                "\n\nREPEATED PUBLISH GUARD: Publish was already attempted and no success state appeared. "
                                "Do NOT keep clicking Publish. Inspect the current page for any still-missing required field, dependent dropdown, or unconfigured builder component before trying again."
                            )
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"⚠ Repeated publish guard snapshot failed: {e}")

                    desired_label = ""
                    desired_candidates: List[str] = []
                    expected_builder = self._normalize_visible_option_label(
                        scenario_expectations.get("builder_component", "")
                    )
                    expected_submit = self._normalize_visible_option_label(
                        scenario_expectations.get("submit_action", "")
                    )
                    if expected_builder:
                        desired_candidates.append(expected_builder)
                    if expected_submit:
                        desired_candidates.append(expected_submit)
                    desired_candidates.extend(
                        [
                            "date picker",
                            "save form",
                            "text input",
                            "paragraph input",
                            "publish form",
                            "form step",
                            "form section",
                        ]
                    )
                    for candidate in desired_candidates:
                        if candidate in thought_lower:
                            desired_label = candidate
                            break

                    if (
                        recent_combobox_trigger_ref
                        and current_ref == recent_combobox_trigger_ref
                        and desired_label
                    ):
                        matching_refs = [
                            f"{ref} ({label})"
                            for ref, label in ref_labels.items()
                            if desired_label in label.lower()
                        ]
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            latest_page_observation_text = snap_str
                            _precomputed_result_str = snap_str
                            note = (
                                f"\n\nLABEL GUARD: ref {current_ref} was the previous combobox trigger, "
                                f"not the intended '{desired_label}' control. "
                            )
                            if matching_refs:
                                note += "Use one of these fresh visible refs instead: " + ", ".join(matching_refs[:3]) + "."
                            else:
                                note += "Take a fresh look at the visible buttons and choose the control whose label matches the intended action."
                            _precomputed_result_for_llm = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            ) + note
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"⚠ Label guard snapshot failed: {e}")

                    elif desired_label and current_label and desired_label not in current_label:
                        matching_refs = [
                            f"{ref} ({label})"
                            for ref, label in ref_labels.items()
                            if desired_label in label.lower()
                        ]
                        if matching_refs:
                            try:
                                snap_result = await session.call_tool("browser_snapshot", {})
                                snap_str = str(snap_result)
                                latest_page_observation_text = snap_str
                                _precomputed_result_str = snap_str
                                _precomputed_result_for_llm = compressor.compress(
                                    snap_str,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                ) + (
                                    f"\n\nLABEL GUARD: ref {current_ref} is labeled '{ref_labels.get(current_ref, current_ref)}', "
                                    f"which does not match the intended '{desired_label}' action. "
                                    f"Use a matching visible ref instead: {', '.join(matching_refs[:3])}."
                                )
                                _skip_tool_execution = True
                            except Exception as e:
                                print(f"⚠ Label mismatch snapshot failed: {e}")

                if (
                    action_name == "browser_click"
                    and current_ref
                    and open_combobox_trigger_ref
                    and current_ref == open_combobox_trigger_ref
                ):
                    open_combobox_repeat_count += 1
                    print(
                        "⚠ Combobox trigger reuse blocked: "
                        f"{current_ref} is already open, refreshing options instead of clicking again"
                    )
                    try:
                        snap_result = await session.call_tool("browser_snapshot", {})
                        snap_str = str(snap_result)
                        _precomputed_result_str = snap_str
                        _precomputed_result_for_llm = compressor.compress(
                            snap_str,
                            site_type=site_type,
                            max_chars=max_snapshot_chars,
                            max_products=max_prod,
                        ) + (
                            "\n\nCOMBOBOX GUARD: The trigger ref "
                            f"{current_ref} is already open. Do NOT click it again. "
                            "Choose one of the visible option refs from VISIBLE OPTIONS, BUTTONS, or LINKS."
                        )
                        if open_combobox_repeat_count >= 2:
                            _precomputed_result_for_llm += (
                                "\n\nCOMBOBOX LOOP WARNING: You retried the same trigger multiple times with no new outcome. "
                                "Assume the expected option may not exist in the current list. "
                                "Use only the currently visible options, pick a different valid route, or abandon the unsupported assumption."
                            )
                        _skip_tool_execution = True
                    except Exception as e:
                        print(f"⚠ Combobox reuse recovery snapshot failed: {e}")

                elif action_name == "browser_click" and current_ref:
                    open_combobox_repeat_count = 0

                if (
                    not _skip_tool_execution
                    and action_name == "browser_click"
                    and current_ref
                    and current_ref in stale_refs
                ):
                    print(f"⚠ Stale ref blocked: {current_ref} is no longer valid, refreshing snapshot")
                    try:
                        snap_result = await session.call_tool("browser_snapshot", {})
                        snap_str = str(snap_result)
                        _precomputed_result_str = snap_str
                        _precomputed_result_for_llm = compressor.compress(
                            snap_str,
                            site_type=site_type,
                            max_chars=max_snapshot_chars,
                            max_products=max_prod,
                        ) + (
                            "\n\nSTALE REF GUARD: ref "
                            f"{current_ref} was already reported invalid in the current page snapshot. "
                            "Do NOT reuse it. Pick a fresh visible ref from this updated observation."
                        )
                        _skip_tool_execution = True
                    except Exception as e:
                        print(f"⚠ Stale ref recovery snapshot failed: {e}")

                if action_name == "browser_type" and isinstance(action_input, dict):
                    auth_identity_typed_this_step = False
                    if "text" not in action_input and "value" in action_input:
                        action_input["text"] = action_input.pop("value")
                    if "text" not in action_input and isinstance(action_input.get("values"), list):
                        normalized_values = [
                            str(v).strip()
                            for v in action_input.get("values", [])
                            if str(v).strip()
                        ]
                        if normalized_values:
                            action_input["text"] = normalized_values[0]
                        action_input.pop("values", None)
                    if "target" not in action_input and last_interaction_target:
                        action_input["target"] = last_interaction_target
                    if "ref" not in action_input and isinstance(action_input.get("target"), str):
                        action_input["ref"] = action_input["target"]

                    target_ref = str(action_input.get("ref") or action_input.get("target") or "").strip()
                    desired_typed_text = str(action_input.get("text") or "").strip()
                    previous_same_type = False
                    if target_ref and desired_typed_text and not auth_surface_active:
                        for previous_step in steps_detail:
                            if previous_step.get("action") != "browser_type":
                                continue
                            previous_input = previous_step.get("input") or {}
                            if not isinstance(previous_input, dict):
                                continue
                            previous_ref = str(
                                previous_input.get("ref")
                                or previous_input.get("target")
                                or previous_input.get("selector")
                                or ""
                            ).strip()
                            previous_text = str(previous_input.get("text") or previous_input.get("value") or "").strip()
                            previous_result = str(previous_step.get("result_preview") or "")
                            if (
                                previous_ref == target_ref
                                and previous_text == desired_typed_text
                                and "TOOL ERROR" not in previous_result
                            ):
                                previous_same_type = True
                                break
                    if previous_same_type:
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            latest_page_observation_text = snap_str
                            _precomputed_result_str = snap_str
                            target_label = self._extract_visible_ref_labels(snap_str).get(target_ref, target_ref)
                            _precomputed_result_for_llm = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            ) + (
                                f"\n\nREPEATED TYPE BLOCKED: ref={target_ref} ({target_label}) was already filled with "
                                f"value=\"{desired_typed_text}\" earlier in this run. Accessibility snapshots often omit inactive textbox values. "
                                "Do NOT retype this field again unless a visible validation message explicitly names it as empty. "
                                "Continue by saving once, inspecting validation, or completing a different missing required field."
                            )
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"âš  Repeated type guard snapshot failed: {e}")

                    if target_ref and latest_page_observation_text:
                        ref_labels = self._extract_visible_ref_labels(latest_page_observation_text)
                        target_label = ref_labels.get(target_ref, "")
                        target_label_lower = target_label.lower()
                        remembered_field = typed_field_values.get(target_ref)
                        if (
                            not _skip_tool_execution
                            and not auth_surface_active
                            and desired_typed_text
                            and remembered_field
                            and remembered_field.get("value") == desired_typed_text
                        ):
                            try:
                                snap_result = await session.call_tool("browser_snapshot", {})
                                snap_str = str(snap_result)
                                latest_page_observation_text = snap_str
                                _precomputed_result_str = snap_str
                                remembered_label = remembered_field.get("label") or target_label or target_ref
                                _precomputed_result_for_llm = compressor.compress(
                                    snap_str,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                ) + (
                                    f"\n\nTYPED FIELD MEMORY: '{remembered_label}' ref={target_ref} was already filled "
                                    f"with value=\"{desired_typed_text}\" earlier in this run. "
                                    "Do NOT keep retyping it just because the accessibility snapshot omits the value when the field is not focused. "
                                    "Move to the next missing required field, select the next combobox, or inspect validation after saving."
                                )
                                _skip_tool_execution = True
                            except Exception as e:
                                print(f"âš  Typed field memory snapshot failed: {e}")
                        if (
                            not _skip_tool_execution
                            and target_label_lower in completed_core_field_labels
                        ):
                            try:
                                snap_result = await session.call_tool("browser_snapshot", {})
                                snap_str = str(snap_result)
                                latest_page_observation_text = snap_str
                                _precomputed_result_str = snap_str
                                _precomputed_result_for_llm = compressor.compress(
                                    snap_str,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                ) + (
                                    f"\n\nCORE FIELD GUARD: '{target_label}' was already completed. "
                                    "Do not re-enter it unless the visible value was actually cleared. "
                                    "Continue with the next missing required field, visible combobox selection, builder action, or publish step."
                                )
                                _skip_tool_execution = True
                            except Exception as e:
                                print(f"⚠ Core field guard snapshot failed: {e}")
                        if (
                            builder_content_added_seen
                            and target_label_lower in completed_core_field_labels
                        ):
                            try:
                                snap_result = await session.call_tool("browser_snapshot", {})
                                snap_str = str(snap_result)
                                latest_page_observation_text = snap_str
                                _precomputed_result_str = snap_str
                                _precomputed_result_for_llm = compressor.compress(
                                    snap_str,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                ) + (
                                    f"\n\nFORM RESET GUARD: '{target_label}' was already completed earlier and builder content is already present. "
                                    "Do NOT reset core form fields now. Continue with missing dependent fields, builder configuration, or a single publish attempt."
                                )
                                _skip_tool_execution = True
                            except Exception as e:
                                print(f"⚠ Form reset guard snapshot failed: {e}")
                        if (
                            not _skip_tool_execution
                            and (
                                self._looks_like_builder_palette_label(target_label)
                                or (last_builder_palette_ref and target_ref == last_builder_palette_ref)
                            )
                        ):
                            try:
                                snap_result = await session.call_tool("browser_snapshot", {})
                                snap_str = str(snap_result)
                                latest_page_observation_text = snap_str
                                _precomputed_result_str = snap_str
                                post_add_markers = self._builder_content_added_markers(snap_str)
                                effective_label = target_label or last_builder_palette_label or target_ref
                                note = (
                                    f"\n\nBUILDER TYPE GUARD: ref {target_ref} is '{effective_label}', which is a builder palette control/card, not an editable text field. "
                                )
                                if post_add_markers:
                                    builder_content_added_seen = True
                                    builder_palette_inspection_pending = False
                                    note += (
                                        "A builder field was already added successfully because these controls are visible: "
                                        + ", ".join(post_add_markers)
                                        + ". Do NOT type into the palette card. Continue with any remaining required fields or publish using fresh refs."
                                    )
                                else:
                                    note += (
                                        "Clicking it adds a component to the form builder. "
                                        "Do NOT type into the palette card itself. Use browser_snapshot to inspect the newly added field or choose another visible editable textbox."
                                    )
                                    builder_palette_inspection_pending = True
                                _precomputed_result_for_llm = compressor.compress(
                                    snap_str,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                ) + note
                                _skip_tool_execution = True
                            except Exception as e:
                                print(f"⚠ Builder type guard snapshot failed: {e}")

                    coerced_auth_input = self._coerce_auth_text(
                        action_input,
                        credentials,
                        auth_surface_active,
                    )
                    if coerced_auth_input != action_input:
                        print(
                            "🔐 Auth typing guard: forcing exact credentials for "
                            f"{action_input.get('target') or action_input.get('selector') or action_input.get('ref') or '<unknown target>'}"
                        )
                        action_input = coerced_auth_input

                    auth_flow_state = self._extract_auth_flow_state(last_auth_snapshot_text)
                    desired_text = str(action_input.get("text") or "")
                    username_value = str(credentials.get("username") or "").strip()
                    password_value = str(credentials.get("password") or "").strip()
                    if (
                        auth_surface_active
                        and desired_text
                        and username_value
                        and desired_text == username_value
                        and auth_flow_state.get("has_identity_input")
                        and not auth_flow_state.get("has_password_input")
                        and auth_flow_state.get("continue_ref")
                    ):
                        auth_identity_typed_this_step = True
                    if (
                        auth_surface_active
                        and desired_text
                        and password_value
                        and desired_text == password_value
                        and not auth_flow_state.get("has_password_input")
                        and auth_flow_state.get("continue_ref")
                    ):
                        next_ref = str(auth_flow_state["continue_ref"])
                        print(
                            "🔐 Two-step auth guard: password field not visible yet; "
                            f"advancing with auth button {next_ref} instead of typing password."
                        )
                        auth_identity_advance_pending = False
                        action_name = "browser_click"
                        action_input = {"ref": next_ref, "target": next_ref}

                if (
                    not _skip_tool_execution
                    and action_name == "browser_fill_form"
                    and isinstance(action_input, dict)
                    and not isinstance(action_input.get("fields"), list)
                ):
                    field_summaries = []
                    for ref, info in typed_field_values.items():
                        label = info.get("label") or ref
                        value = info.get("value") or ""
                        if value:
                            field_summaries.append(f"{label} ref={ref} value=\"{value}\"")
                    _precomputed_result_str = latest_page_observation_text or ""
                    _precomputed_result_for_llm = (
                        "BROWSER_FILL_FORM BLOCKED: The tool requires a fields array schema, and this action did not provide it. "
                        "Do not retry browser_fill_form with arbitrary ref keys. "
                        "Previously successful typed fields are: "
                        + ("; ".join(field_summaries[:6]) if field_summaries else "none recorded")
                        + ". Continue with normal browser_click/browser_type actions, or inspect validation after Save."
                    )
                    _skip_tool_execution = True

                if (
                    not _skip_tool_execution
                    and action_name == "browser_run_code_unsafe"
                    and isinstance(action_input, dict)
                ):
                    code_text = str(action_input.get("code") or action_input.get("function") or "")
                    if re.search(r"\b(?:const|let|await\s+page|document\.querySelector)", code_text):
                        _precomputed_result_str = latest_page_observation_text or ""
                        _precomputed_result_for_llm = (
                            "UNSAFE CODE BLOCKED: Do not use browser_run_code_unsafe to set form values or click options. "
                            "This environment executes snippets differently, so raw 'const', 'await page', and direct DOM mutation attempts often fail. "
                            "Use browser_type/browser_click with visible refs. If a typed textbox looks empty, trust the earlier successful browser_type unless validation explicitly says it is empty."
                        )
                        _skip_tool_execution = True

                # Normalize browser_wait_for parameters and units to avoid runaway waits.
                if action_name == "browser_wait_for" and isinstance(action_input, dict):
                    if "time" not in action_input and "timeout" in action_input:
                        action_input["time"] = action_input.pop("timeout")

                    # Fallback when model omits required keys.
                    if not any(k in action_input for k in ("time", "text", "textGone")):
                        action_input["time"] = runtime_profile["preferred_wait_seconds"]

                    if "time" in action_input:
                        try:
                            t = int(float(action_input.get("time") or 0))
                        except Exception:
                            t = 0

                        # If model provides milliseconds (e.g. 5000), convert to seconds.
                        if t > 120:
                            t = max(1, int(round(t / 1000.0)))

                        # Clamp waits according to persona patience so behavior stays realistic.
                        max_wait = runtime_profile["preferred_wait_seconds"]
                        if runtime_profile["careful"]:
                            max_wait = min(15, max_wait + 2)
                        t = max(1, min(t, max_wait))
                        action_input["time"] = t

                    # Some guard paths (e.g., Booking visible typing) precompute an
                    # observation and should skip the normal tool execution branch.
                    _skip_tool_execution = False
                    _precomputed_result_str = None
                    _precomputed_result_for_llm = None

                # Booking-specific typing guard: browser_type fills directly in Playwright,
                # so replace it with visible key presses and then snapshot the dropdown.
                if "booking.com" in (start_url or "").lower() and action_name == "browser_type" and isinstance(action_input, dict):
                    typed_text = str(action_input.get("text") or action_input.get("value") or "")
                    target_ref = str(action_input.get("ref") or "").strip()

                    if target_ref and "browser_click" in tools_dict:
                        try:
                            await tools_dict["browser_click"].ainvoke({"ref": target_ref, "target": target_ref})
                        except Exception as e:
                            print(f"⚠ Booking pre-click before typing failed: {e}")

                    if typed_text and "browser_press_key" in tools_dict:
                        print(f"⌨️ Booking visible typing guard: typing '{typed_text}' char-by-char")

                        # Always clear existing value first to avoid "ParisParis..."
                        # when the model retries the same typing action.
                        try:
                            await tools_dict["browser_press_key"].ainvoke({"key": "Control+a"})
                            await tools_dict["browser_press_key"].ainvoke({"key": "Delete"})
                        except Exception as e:
                            print(f"⚠ Booking pre-clear before typing failed: {e}")

                        for char in typed_text:
                            key = "Space" if char == " " else char
                            try:
                                await tools_dict["browser_press_key"].ainvoke({"key": key})
                            except Exception as e:
                                msg = (
                                    f"BOOKING SAFETY: failed while typing '{typed_text}' char-by-char. "
                                    "Use browser_click on the field, then browser_press_key to type characters visibly."
                                )
                                print(f"⚠️ {msg} ({e})")
                                messages.append(HumanMessage(content=msg))
                                steps_detail.append({
                                    "step": step + 1,
                                    "action": action_name,
                                    "error": msg,
                                    "input": action_input,
                                })
                                invalid_format_streak += 1
                                continue

                        # Take a fresh snapshot so the autocomplete list is visible to the LLM.
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            _precomputed_result_for_llm = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            )
                            _precomputed_result_str = snap_str
                            _last_compressed = _precomputed_result_for_llm
                            print("✓ Booking visible typing completed; snapshot refreshed for dropdown selection")
                            # Skip default browser_type fill path, but continue the loop
                            # normally so observation is fed back and step increments.
                            _skip_tool_execution = True
                            action_name = "browser_type"
                            action_input = {"text": typed_text, "ref": target_ref}
                        except Exception as e:
                            print(f"⚠ Booking post-type snapshot failed: {e}")

                # Booking-specific safety: do not allow browser_evaluate to mutate
                # destination/date/sort fields directly when a visible control exists.
                if "booking.com" in (start_url or "").lower() and action_name == "browser_evaluate" and isinstance(action_input, dict):
                    function_text = str(action_input.get("function") or "")
                    direct_mutation_patterns = [
                        r"\.value\s*=",
                        r"setAttribute\s*\(\s*['\"]value['\"]",
                        r"selectedIndex\s*=",
                        r"dispatchEvent\s*\(",
                        r"location\.reload\s*\(",
                    ]
                    if any(_re.search(pattern, function_text, flags=_re.IGNORECASE) for pattern in direct_mutation_patterns):
                        msg = (
                            "BOOKING SAFETY: browser_evaluate cannot be used to set destination/date/sort values directly. "
                            "Use browser_click to open the field, browser_type to enter text, browser_wait_for for the dropdown, "
                            "browser_snapshot to see refs, then browser_click the visible suggestion or calendar cell."
                        )
                        print(f"⚠️ {msg}")
                        messages.append(HumanMessage(content=msg))
                        steps_detail.append({
                            "step": step + 1,
                            "action": action_name,
                            "error": msg,
                            "input": action_input,
                        })
                        invalid_format_streak += 1
                        continue

                auth_flow_state = self._extract_auth_flow_state(last_auth_snapshot_text)
                auth_continue_ref = str(auth_flow_state.get("continue_ref") or "").strip()
                auth_identity_value_present = self._auth_identity_value_present(
                    last_auth_snapshot_text,
                    str(credentials.get("username") or "").strip(),
                )
                if (
                    auth_surface_active
                    and (auth_identity_advance_pending or auth_identity_value_present)
                    and auth_flow_state.get("has_identity_input")
                    and not auth_flow_state.get("has_password_input")
                    and auth_continue_ref
                ):
                    requested_ref = ""
                    if isinstance(action_input, dict):
                        requested_ref = str(action_input.get("ref") or action_input.get("target") or "").strip()
                    if not (action_name == "browser_click" and requested_ref == auth_continue_ref):
                        print(
                            "🔐 Identity-first auth guard: username/email step already filled; "
                            f"forcing click on auth button {auth_continue_ref} before any other action."
                        )
                        auth_identity_advance_pending = True
                        action_name = "browser_click"
                        action_input = {"ref": auth_continue_ref, "target": auth_continue_ref}

                if isinstance(action_input, dict):
                    missing_click_target = (
                        action_name == "browser_click"
                        and not str(action_input.get("ref") or action_input.get("target") or action_input.get("selector") or "").strip()
                    )
                    if missing_click_target:
                        requirements = self._create_post_submit_requirements(verification_state)
                        ref_labels = self._extract_visible_ref_labels(latest_page_observation_text or "")
                        recovery_ref = ""
                        if (
                            strict_done
                            and verification_state.get("profile_kind") == "create"
                            and verification_state.get("submit_action_seen")
                            and requirements.get("detail_verification_required")
                            and not verification_state.get("post_submit_evidence_seen")
                        ):
                            for label in ("Edit Project", "View", "Details", "Open"):
                                recovery_ref = self._find_visible_ref_by_label(ref_labels, label)
                                if recovery_ref:
                                    break
                        if recovery_ref:
                            print(
                                "🧭 Empty click recovery: redirecting browser_click({}) "
                                f"to visible verification control ref {recovery_ref}."
                            )
                            action_input = {"ref": recovery_ref, "target": recovery_ref}
                            current_ref = recovery_ref
                            current_label_raw = ref_labels.get(recovery_ref, current_label_raw)
                        else:
                            print("🧭 Empty click recovery: using browser_snapshot instead of invalid browser_click({}).")
                            action_name = "browser_snapshot"
                            action_input = {}
                            current_ref = ""
                            current_label_raw = ""

                    missing_code_function = (
                        action_name == "browser_run_code_unsafe"
                        and not str(action_input.get("function") or action_input.get("code") or "").strip()
                    )
                    missing_navigation_url = (
                        action_name == "browser_navigate"
                        and not str(action_input.get("url") or "").strip()
                    )
                    if missing_code_function or missing_navigation_url:
                        print(
                            "🧭 Empty action recovery: using browser_snapshot instead of executing "
                            f"{action_name} with missing required input."
                        )
                        action_name = "browser_snapshot"
                        action_input = {}
                        current_ref = ""
                        current_label_raw = ""

                safe_action_input = _redact_runtime_secrets(action_input, credentials)
                print(f"🎬 Executing: {action_name}({safe_action_input})")
                objective_reached = False
                try:
                    if _skip_tool_execution:
                        result_str = _precomputed_result_str or ""
                        result_for_llm = _precomputed_result_for_llm or ""
                    else:
                        tool_result = await tools_dict[action_name].ainvoke(action_input)

                        # Extract text content properly (avoid repr escaping)
                        result_str = None
                        if isinstance(tool_result, list):
                            text_parts = []
                            for item in tool_result:
                                if isinstance(item, dict) and 'text' in item:
                                    text_parts.append(item['text'])
                                elif hasattr(item, 'text'):
                                    text_parts.append(item.text)
                                else:
                                    text_parts.append(str(item))
                            result_str = '\n'.join(text_parts)
                        elif hasattr(tool_result, 'text'):
                            result_str = tool_result.text
                        elif isinstance(tool_result, str):
                            result_str = tool_result
                        else:
                            result_str = str(tool_result)

                        # If result_str still looks like repr of MCP content list,
                        # extract the text payload
                        if result_str.startswith("[{") or result_str.startswith("[Content"):
                            try:
                                import ast
                                parsed = ast.literal_eval(result_str)
                                if isinstance(parsed, list):
                                    texts = [
                                        it['text'] for it in parsed
                                        if isinstance(it, dict) and 'text' in it
                                    ]
                                    if texts:
                                        result_str = '\n'.join(texts)
                            except Exception:
                                # Regex fallback: extract text between 'text': '...'
                                text_m = _re.search(
                                    r"'text':\s*'((?:[^'\\]|\\.)*)'", result_str)
                                if text_m and len(text_m.group(1)) > 50:
                                    result_str = text_m.group(1).replace(
                                        '\\n', '\n').replace("\\'", "'")

                        # Compress any result that already includes fresh page state/snapshot,
                        # not just explicit snapshot tools. This keeps refs visible after clicks,
                        # goBack, waits, and other actions that trigger a rerender/navigation.
                        if (
                            action_name in ("browser_navigate", "browser_snapshot", "browser_navigate_back")
                            or self._result_contains_snapshot(result_str)
                        ):
                            latest_page_observation_text = result_str
                            builder_markers_after_action = self._builder_content_added_markers(result_str)
                            if builder_markers_after_action:
                                builder_content_added_seen = True
                                builder_palette_inspection_pending = False
                            result_for_llm = compressor.compress(
                                result_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            )
                            structured_ui_state = self._build_structured_ui_state(result_str)
                            if structured_ui_state:
                                result_for_llm += "\n\n" + structured_ui_state
                            if ActionExecutor._looks_like_creation_url(self._extract_page_url(result_str)):
                                required_labels = self._extract_required_form_field_labels(result_str)
                                if required_labels:
                                    result_for_llm += (
                                        "\n\nREQUIRED FIELDS VISIBLE: "
                                        + ", ".join(required_labels[:6])
                                        + ". Fill or select every visible required field (marked with *) before trying to save/publish. "
                                          "Selecting a value in one dropdown can reveal a new required dependent field — re-check FORM CONTROLS after each commit."
                                    )
                                builder_markers = builder_markers_after_action
                                if builder_markers:
                                    result_for_llm += (
                                        "\n\nBUILDER CONTENT DETECTED: A form field/section appears to have been added successfully. "
                                        "Visible builder item controls: "
                                        + ", ".join(builder_markers)
                                        + ". Do NOT type into the palette card that added it. Continue with remaining required fields or publish."
                                    )
                                elif (
                                    action_name == "browser_click"
                                    and current_ref
                                    and current_ref == last_builder_palette_ref
                                    and builder_palette_inspection_pending
                                ):
                                    result_for_llm += (
                                        "\n\nBUILDER PALETTE NOTE: You clicked a builder palette control, which adds a component instead of accepting text directly. "
                                        "Inspect the updated builder area for newly created controls before typing or publishing."
                                    )
                        else:
                            result_for_llm = result_str[:1500]
                            if len(result_str) > 1500:
                                result_for_llm += "\n... (truncated)"

                        if action_name == "browser_type" and isinstance(action_input, dict):
                            typed_text = str(action_input.get("text") or "").strip()
                            typed_ref = str(action_input.get("ref") or action_input.get("target") or "").strip()
                            if typed_text and typed_ref:
                                typed_label = ""
                                if latest_page_observation_text:
                                    typed_label = self._extract_visible_ref_labels(
                                        latest_page_observation_text
                                    ).get(typed_ref, "")
                                safe_typed_text = str(_redact_runtime_secrets(typed_text, credentials))
                                preview = safe_typed_text if len(safe_typed_text) <= 60 else safe_typed_text[:57] + "..."
                                label_part = f' ("{typed_label}")' if typed_label else ""
                                result_for_llm += (
                                    f"\n\nTYPED CONFIRMED: ref {typed_ref}{label_part} "
                                    f'now contains "{preview}". '
                                    "Do NOT retype this field. Move on to the next required field or save."
                                )

                        detected_option_refs = self._extract_option_refs_from_text(result_str)
                        # The clicked element counts as a combobox trigger if the snapshot
                        # labels it as a combobox AND the click revealed visible option refs.
                        # No hardcoded field-name list: anything that behaves like a combobox is one.
                        clicked_combobox_trigger = (
                            action_name == "browser_click"
                            and current_ref
                            and detected_option_refs
                            and current_ref not in detected_option_refs
                            and current_label_raw
                            and bool(re.search(
                                r'combobox\s+"' + re.escape(current_label_raw) + r'"',
                                latest_page_observation_text or result_str or "",
                                flags=re.IGNORECASE,
                            ))
                        )
                        if clicked_combobox_trigger:
                            open_combobox_trigger_ref = current_ref
                            open_combobox_repeat_count = 0
                            open_combobox_option_refs = detected_option_refs
                            visible_labels = self._extract_visible_ref_labels(result_str)
                            visible_choices = [
                                f"{ref} ({visible_labels.get(ref, ref)})"
                                for ref in sorted(open_combobox_option_refs)
                            ]
                            result_for_llm = compressor.compress(
                                result_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            ) + (
                                "\n\nCOMBOBOX OPEN: "
                                f"'{current_label_raw}' ref={current_ref} is open. "
                                "Next action must click exactly one visible option ref: "
                                + ", ".join(visible_choices[:8])
                                + ". Do NOT retry the trigger and do NOT use browser_select_option on this custom combobox."
                            )

                        if (
                            action_name == "browser_select_option"
                            and "custom combobox recovery" in result_str.lower()
                        ):
                            trigger_ref = ""
                            if isinstance(action_input, dict):
                                trigger_ref = str(action_input.get("ref") or action_input.get("target") or "").strip()
                            open_combobox_trigger_ref = trigger_ref or current_ref or None
                            open_combobox_repeat_count = 0
                            open_combobox_option_refs = self._extract_option_refs_from_text(result_str)
                            latest_page_observation_text = result_str
                            result_for_llm = compressor.compress(
                                result_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            )
                            structured_ui_state = self._build_structured_ui_state(result_str)
                            if structured_ui_state:
                                result_for_llm += "\n\n" + structured_ui_state
                            if open_combobox_option_refs:
                                visible_labels = self._extract_visible_ref_labels(result_str)
                                visible_choices = [
                                    f"{ref} ({visible_labels.get(ref, ref)})"
                                    for ref in sorted(open_combobox_option_refs)
                                ]
                                result_for_llm += (
                                    "\n\nCUSTOM COMBOBOX STATE: The dropdown is open, but the field is NOT selected yet. "
                                    "Your next action must click one of the visible option refs: "
                                    + ", ".join(visible_choices[:4])
                                    + ". Do not continue to other fields until one option is clicked."
                                )
                            else:
                                result_for_llm += (
                                    "\n\nCUSTOM COMBOBOX STATE: The dropdown is open, but the field is NOT selected yet. "
                                    "Take a fresh snapshot and click one visible option ref next."
                                )

                        if action_name == "browser_type" and current_label_raw:
                            # Track any successfully-typed field as 'completed'. The CORE FIELD
                            # GUARD above uses this set to detect retypes on filled fields,
                            # regardless of which field it is.
                            normalized_label = current_label_raw.strip().lower()
                            completed_core_field_labels.add(normalized_label)
                            publish_attempt_count = 0
                        elif action_name == "browser_click" and current_label_raw:
                            if self._looks_like_builder_palette_label(current_label_raw):
                                publish_attempt_count = 0
                            elif self._looks_like_publish_label(current_label_raw):
                                publish_attempt_count += 1

                        if action_name == "browser_click" and current_ref and current_ref in open_combobox_option_refs:
                            try:
                                selected_pending_required = bool(
                                    pending_required_field_ref
                                    and open_combobox_trigger_ref
                                    and open_combobox_trigger_ref == pending_required_field_ref
                                )
                                selected_trigger_ref = open_combobox_trigger_ref
                                selected_trigger_label = ""
                                selected_option_label = ""
                                if selected_trigger_ref and latest_page_observation_text:
                                    ref_labels_before_click = self._extract_visible_ref_labels(
                                        latest_page_observation_text
                                    )
                                    selected_trigger_label = ref_labels_before_click.get(selected_trigger_ref, "")
                                    selected_option_label = ref_labels_before_click.get(current_ref, "")

                                snap_text = ""
                                option_selected_confirmed = False
                                # Generic post-click snapshot retry: stop as soon as the
                                # dropdown closes (no option refs / not option-only state).
                                # No knowledge of any specific field name.
                                for snapshot_idx in range(3):
                                    if snapshot_idx > 0 and "browser_click" in tools_dict:
                                        try:
                                            await tools_dict["browser_click"].ainvoke({"ref": current_ref, "target": current_ref})
                                        except Exception as retry_click_err:
                                            print(f"⚠ Combobox option retry click failed: {retry_click_err}")
                                    if snapshot_idx > 0:
                                        await asyncio.sleep(0.6)
                                    snap_after_option = await session.call_tool("browser_snapshot", {})
                                    candidate_text = str(snap_after_option)
                                    snap_text = candidate_text
                                    remaining_option_refs = self._extract_option_refs_from_text(candidate_text)
                                    option_still_open = bool(
                                        remaining_option_refs
                                        and (
                                            current_ref in remaining_option_refs
                                            or self._observation_is_option_only(candidate_text)
                                        )
                                    )
                                    if not option_still_open:
                                        option_selected_confirmed = True
                                        break

                                clicked_combobox_option = True
                                result_str = snap_text
                                latest_page_observation_text = snap_text
                                if option_selected_confirmed:
                                    recent_combobox_trigger_ref = open_combobox_trigger_ref
                                    open_combobox_trigger_ref = None
                                    open_combobox_repeat_count = 0
                                    open_combobox_option_refs = set()
                                    result_for_llm = compressor.compress(
                                        snap_text,
                                        site_type=site_type,
                                        max_chars=max_snapshot_chars,
                                        max_products=max_prod,
                                    ) + (
                                        "\n\nCOMBOBOX OPTION SELECTED: A dropdown option was chosen and the dropdown is no longer open. "
                                        "Use fresh visible refs from this updated page state for the next action. "
                                        "Do NOT reuse the previous combobox trigger ref unless you intentionally need to reopen that field. "
                                        "If a new required field appeared after this selection, complete that new field next."
                                    )
                                else:
                                    open_combobox_repeat_count += 1
                                    open_combobox_option_refs = self._extract_option_refs_from_text(snap_text) or open_combobox_option_refs
                                    result_for_llm = compressor.compress(
                                        snap_text,
                                        site_type=site_type,
                                        max_chars=max_snapshot_chars,
                                        max_products=max_prod,
                                    ) + (
                                        "\n\nCOMBOBOX OPTION NOT CONFIRMED: The dropdown still appears open after clicking "
                                        f"'{selected_option_label or current_ref}'. Do NOT use browser_select_option or JavaScript. "
                                        "Click a visible option ref once more, or press Enter if the intended option is focused."
                                    )
                                structured_ui_state = self._build_structured_ui_state(snap_text)
                                if structured_ui_state:
                                    result_for_llm += "\n\n" + structured_ui_state
                                if selected_pending_required and option_selected_confirmed:
                                    pending_required_field_label = None
                                    pending_required_field_ref = None
                            except Exception as e:
                                print(f"⚠ Post-option snapshot failed: {e}")

                    if (
                        not _skip_tool_execution
                        and strict_done
                        and verification_state.get("profile_kind") == "create"
                        and "browser_evaluate" in tools_dict
                        and grid_record_open_recovery_attempts < 5
                    ):
                        recovery_requirements = self._create_post_submit_requirements(verification_state)
                        if verification_state.get("created_record_name") and not recovery_requirements.get("record_name"):
                            recovery_requirements = dict(recovery_requirements)
                            recovery_requirements["record_name"] = verification_state.get("created_record_name", "")
                        recovery_record_name = str(
                            recovery_requirements.get("record_name")
                            or recovery_requirements.get("project_name")
                            or ""
                        ).strip()
                        recovery_action_candidates = {
                            "browser_snapshot",
                            "browser_click",
                            "browser_evaluate",
                            "browser_press_key",
                            "browser_take_screenshot",
                            "browser_hover",
                            "browser_run_code_unsafe",
                        }
                        should_try_grid_recovery = bool(
                            recovery_record_name
                            and recovery_requirements.get("detail_verification_required")
                            and verification_state.get("submit_action_seen")
                            and not verification_state.get("post_submit_evidence_seen")
                            and action_name in recovery_action_candidates
                            and not ActionExecutor._looks_like_detail_url(
                                self._extract_page_url(latest_page_observation_text or "")
                            )
                            and not (
                                action_name == "browser_click"
                                and re.search(
                                    r"\b(save|submit|publish|create|new)\b",
                                    self._normalize_visible_option_label(current_label_raw),
                                )
                            )
                        )
                        if should_try_grid_recovery:
                            grid_record_open_recovery_attempts += 1
                            print(
                                "Grid record recovery: trying to open saved record "
                                f"'{recovery_record_name}' from visible table/list"
                            )
                            try:
                                recovery_eval = await tools_dict["browser_evaluate"].ainvoke({
                                    "function": self._build_open_record_from_grid_script(recovery_record_name)
                                })
                                await asyncio.sleep(1.0)
                                recovery_snapshot = await session.call_tool("browser_snapshot", {})
                                recovery_snapshot_text = str(recovery_snapshot)
                                result_str = recovery_snapshot_text
                                latest_page_observation_text = recovery_snapshot_text
                                result_for_llm = compressor.compress(
                                    recovery_snapshot_text,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                )
                                structured_ui_state = self._build_structured_ui_state(recovery_snapshot_text)
                                if structured_ui_state:
                                    result_for_llm += "\n\n" + structured_ui_state
                                result_for_llm += (
                                    "\n\nGRID RECORD OPEN RECOVERY: A generic table/list recovery attempted to open "
                                    f'the saved record "{recovery_record_name}". '
                                    f"Recovery result: {str(recovery_eval)[:800]}. "
                                    "Use the fresh snapshot above. If a detail page is now visible, verify the required fields; "
                                    "otherwise use any visible View/Edit/details control from the row. "
                                    "If the detail page hides the saved values and an Edit Project button is visible, click its ref to inspect the fields; "
                                    "do not output browser_click with an empty ACTION_INPUT."
                                )
                            except Exception as recovery_err:
                                result_for_llm += (
                                    "\n\nGRID RECORD OPEN RECOVERY FAILED: Could not automatically open the filtered record row. "
                                    f"Reason: {recovery_err}. Continue with visible refs only; do not use coordinates."
                                )

                    if (
                        not _skip_tool_execution
                        and strict_done
                        and verification_state.get("profile_kind") == "create"
                        and "browser_type" in tools_dict
                        and list_record_filter_recovery_attempts < 1
                    ):
                        list_requirements = self._create_post_submit_requirements(verification_state)
                        if verification_state.get("created_record_name") and not list_requirements.get("record_name"):
                            list_requirements = dict(list_requirements)
                            list_requirements["record_name"] = verification_state.get("created_record_name", "")
                        list_record_name = str(
                            list_requirements.get("record_name")
                            or list_requirements.get("project_name")
                            or ""
                        ).strip()
                        list_recovery_action_candidates = {
                            "browser_snapshot",
                            "browser_wait_for",
                            "browser_click",
                            "browser_evaluate",
                        }
                        should_try_list_filter_recovery = bool(
                            list_record_name
                            and list_requirements.get("requires_saved_record")
                            and not list_requirements.get("detail_verification_required")
                            and verification_state.get("submit_action_seen")
                            and not verification_state.get("post_submit_evidence_seen")
                            and action_name in list_recovery_action_candidates
                            and not ActionExecutor._looks_like_detail_url(
                                self._extract_page_url(latest_page_observation_text or result_str or "")
                            )
                        )
                        if should_try_list_filter_recovery:
                            list_record_filter_recovery_attempts += 1
                            ref_labels = self._extract_visible_ref_labels(latest_page_observation_text or result_str or "")
                            search_ref = ""
                            for ref, label in ref_labels.items():
                                normalized_label = self._normalize_visible_option_label(label)
                                if normalized_label == "search all columns":
                                    search_ref = ref
                                    break
                            if not search_ref:
                                for ref, label in ref_labels.items():
                                    normalized_label = self._normalize_visible_option_label(label)
                                    if (
                                        "filter" in normalized_label
                                        and any(token in normalized_label for token in ("name", "title", "project", "form"))
                                    ):
                                        search_ref = ref
                                        break
                            if search_ref:
                                print(
                                    "List evidence recovery: filtering for saved record "
                                    f"'{list_record_name}' using ref {search_ref}"
                                )
                                try:
                                    await tools_dict["browser_type"].ainvoke({
                                        "ref": search_ref,
                                        "target": search_ref,
                                        "text": list_record_name,
                                    })
                                    await asyncio.sleep(0.8)
                                    filter_snapshot = await session.call_tool("browser_snapshot", {})
                                    filter_snapshot_text = str(filter_snapshot)
                                    result_str = filter_snapshot_text
                                    latest_page_observation_text = filter_snapshot_text
                                    result_for_llm = compressor.compress(
                                        filter_snapshot_text,
                                        site_type=site_type,
                                        max_chars=max_snapshot_chars,
                                        max_products=max_prod,
                                    )
                                    structured_ui_state = self._build_structured_ui_state(filter_snapshot_text)
                                    if structured_ui_state:
                                        result_for_llm += "\n\n" + structured_ui_state
                                    result_for_llm += (
                                        "\n\nLIST RECORD FILTER RECOVERY: The runner filtered the visible list for "
                                        f'"{list_record_name}" after Save because post-save proof was still missing. '
                                        "Use the fresh snapshot above as the only evidence: if the matching row is visible, DONE is allowed for minimal verification; "
                                        "if not, continue with visible refs to find the saved record."
                                    )
                                except Exception as recovery_err:
                                    result_for_llm += (
                                        "\n\nLIST RECORD FILTER RECOVERY FAILED: Could not filter the visible list for the saved record. "
                                        f"Reason: {recovery_err}. Continue with visible refs and collect post-save proof before DONE."
                                    )
                            else:
                                result_for_llm += (
                                    "\n\nLIST RECORD FILTER RECOVERY: No visible global search or name/title filter was found. "
                                    "Use the current visible refs to collect post-save proof before DONE."
                                )

                    if action_name in ("browser_click", "browser_type", "browser_select_option") and isinstance(action_input, dict):
                        target_value = action_input.get("target") or action_input.get("ref") or action_input.get("selector")
                        if isinstance(target_value, str) and target_value.strip():
                            last_interaction_target = target_value.strip()
                    if action_name in ("browser_navigate", "browser_navigate_back"):
                        open_combobox_trigger_ref = None
                        open_combobox_repeat_count = 0
                        open_combobox_option_refs = set()
                        recent_combobox_trigger_ref = None
                        pending_required_field_label = None
                        pending_required_field_ref = None
                        pending_child_field_check_label = None
                        pending_child_field_check_attempts = 0
                    elif action_name in ("browser_type", "browser_select_option"):
                        open_combobox_trigger_ref = None
                        open_combobox_repeat_count = 0
                        open_combobox_option_refs = set()
                    elif action_name == "browser_click" and current_ref and current_ref in open_combobox_option_refs:
                        pass
                    elif action_name == "browser_click" and current_ref and current_ref != open_combobox_trigger_ref:
                        open_combobox_trigger_ref = None
                        open_combobox_repeat_count = 0
                        if recent_combobox_trigger_ref and current_ref != recent_combobox_trigger_ref:
                            recent_combobox_trigger_ref = None
                    if action_name == "browser_click" and current_ref and current_ref == auth_flow_state.get("continue_ref"):
                        auth_identity_advance_pending = False

                    auth_surface_detected = self._looks_like_auth_surface(result_str)
                    auth_surface_active = auth_surface_detected
                    if auth_surface_detected and action_name in ("browser_navigate", "browser_click"):
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            last_auth_snapshot_text = snap_str
                            result_str = snap_str
                            result_for_llm = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            )
                            username = str(credentials.get("username") or "").strip()
                            password = str(credentials.get("password") or "").strip()
                            auth_note = (
                                "\n\nAUTH CONTEXT: An authentication page is visible. "
                                "Inspect the visible fields and continue from this page instead of re-navigating."
                            )
                            if username:
                                auth_note += " Type __PERSONA_USERNAME__ in the username/email field."
                            if password:
                                auth_note += " Type __PERSONA_PASSWORD__ in the password field."
                            auth_flow_state = self._extract_auth_flow_state(snap_str)
                            if (
                                auth_flow_state.get("has_identity_input")
                                and not auth_flow_state.get("has_password_input")
                                and auth_flow_state.get("continue_ref")
                            ):
                                auth_note += (
                                    f" This is an identity-first auth step. "
                                    f"Do not guess a hidden password field. Click the visible Next/Continue button "
                                    f"ref={auth_flow_state['continue_ref']} after the username/email is entered."
                                )
                                if action_name == "browser_type" and 'auth_identity_typed_this_step' in locals() and auth_identity_typed_this_step:
                                    auth_identity_advance_pending = True
                            if auth_flow_state.get("has_password_input"):
                                auth_identity_advance_pending = False
                            result_for_llm += auth_note
                        except Exception as e:
                            print(f"⚠ Auto-snapshot on auth page failed: {e}")
                    elif auth_surface_detected:
                        last_auth_snapshot_text = result_str
                        auth_flow_state = self._extract_auth_flow_state(result_str)
                        if (
                            action_name == "browser_type"
                            and 'auth_identity_typed_this_step' in locals()
                            and auth_identity_typed_this_step
                            and auth_flow_state.get("has_identity_input")
                            and not auth_flow_state.get("has_password_input")
                            and auth_flow_state.get("continue_ref")
                        ):
                            auth_identity_advance_pending = True
                        if auth_flow_state.get("has_password_input"):
                            auth_identity_advance_pending = False
                    else:
                        auth_identity_advance_pending = False

                    # ── BOOKING ROUTE GUARD & LOOP RECOVERY ────────────────────────────
                    if "booking.com" in (start_url or "").lower():
                        _url_match = _re.search(r"Page URL:\s*(\S+)", result_str)
                        _curr_url = _url_match.group(1) if _url_match else ""
                        _curr_url_l = _curr_url.lower()

                        # Track stable Booking pages that represent real progress.
                        if _curr_url and "booking.com" in _curr_url_l and all(
                            bad not in _curr_url_l for bad in (
                                "secure.booking.com/help",
                                "account.booking.com/sign-in",
                            )
                        ):
                            _booking_last_good_url = _curr_url

                        _wrong_route = (
                            "secure.booking.com/help" in _curr_url_l
                            or "account.booking.com/sign-in" in _curr_url_l
                        )

                        if action_name == "browser_click" and _wrong_route and "browser_navigate" in tools_dict:
                            _booking_wrong_route_hits += 1
                            _recovery_url = _booking_last_good_url or "https://www.booking.com"
                            print(f"⚠ Booking wrong-route click detected, recovering to {_recovery_url}")
                            try:
                                await tools_dict["browser_navigate"].ainvoke({"url": _recovery_url})
                                recover_snap = await session.call_tool("browser_snapshot", {})
                                recover_text = str(recover_snap)
                                result_str = recover_text
                                result_for_llm = compressor.compress(
                                    recover_text,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                )
                                result_for_llm += (
                                    "\n\nBOOKING RECOVERY: previous click opened Help/Login path. "
                                    "Do NOT use header refs. Continue only with SEARCH FORM and calendar refs."
                                )
                            except Exception as e:
                                print(f"⚠ Booking wrong-route recovery failed: {e}")

                        # Detect loops: destination combobox repeatedly clicked on results page.
                        _dest_combo_clicked = (
                            action_name == "browser_click"
                            and "getbyrole('combobox', { name: 'où allez-vous ?' }).click()" in result_str.lower()
                            and "searchresults" in _curr_url_l
                        )
                        if _dest_combo_clicked:
                            _booking_destination_reclicks += 1
                        elif action_name == "browser_click":
                            _booking_destination_reclicks = 0

                        if _booking_destination_reclicks >= 2:
                            result_for_llm += (
                                "\n\nBOOKING LOOP WARNING: You are re-clicking destination on results page. "
                                "Next action must target date/calendar refs, not 'Où allez-vous ?'."
                            )

                        _clicked_flex_dates = (
                            action_name == "browser_click"
                            and "inclure les dates" in result_str.lower()
                        )
                        if _clicked_flex_dates:
                            _booking_flex_dates_clicks += 1
                        elif action_name == "browser_click":
                            _booking_flex_dates_clicks = 0

                        if _booking_flex_dates_clicks >= 2:
                            result_for_llm += (
                                "\n\nBOOKING DATE WARNING: You are clicking date-flexibility controls, not calendar day cells. "
                                "Next action must use a ref from DATE PICKER for check-in/check-out days."
                            )

                        _missing_dates_in_url = (
                            "searchresults" in _curr_url_l
                            and ("checkin=" not in _curr_url_l or "checkout=" not in _curr_url_l)
                        )
                        _date_selection_stuck = (
                            _booking_flex_dates_clicks >= 2 or _booking_destination_reclicks >= 3
                        )
                        if _missing_dates_in_url and _date_selection_stuck and "browser_navigate" in tools_dict:
                            _recovery_src = _curr_url or _booking_last_good_url
                            _dated_url = _inject_booking_dates(_recovery_src)
                            if _dated_url:
                                print(f"⚠ Booking date-selection stuck, recovering via dated URL: {_dated_url}")
                                try:
                                    await tools_dict["browser_navigate"].ainvoke({"url": _dated_url})
                                    recover_snap = await session.call_tool("browser_snapshot", {})
                                    recover_text = str(recover_snap)
                                    result_str = recover_text
                                    result_for_llm = compressor.compress(
                                        recover_text,
                                        site_type=site_type,
                                        max_chars=max_snapshot_chars,
                                        max_products=max_prod,
                                    )
                                    result_for_llm += (
                                        "\n\nBOOKING DATE RECOVERY: weekend dates were injected in URL after repeated date-selection drift. "
                                        "Continue with filters, open two hotels in separate tabs, and review cancellation policy."
                                    )
                                    _booking_flex_dates_clicks = 0
                                    _booking_destination_reclicks = 0
                                except Exception as e:
                                    print(f"⚠ Booking dated URL recovery failed: {e}")

                    # ── AUTO-FILL LOGIN FORMS ────────────────────────────
                    # Detect login forms and auto-fill with credentials
                    if "wallstreetsurvivor" in (start_url or "").lower() and credentials.get("username") and credentials.get("password"):
                        if action_name in ("browser_navigate", "browser_snapshot", "browser_click"):
                            # Check if already logged in (dashboard/portfolio visible)
                            is_logged_in = (
                                "dashboard" in result_str.lower() or
                                "portfolio" in result_str.lower() or
                                "logout" in result_str.lower() or
                                "account" in (start_url or "").lower()
                            )

                            if is_logged_in:
                                print("✅ Already logged in to Wall Street Survivor - skipping login")
                                print("   Session active for configured user")
                            # Check if this is a login page
                            elif ("login" in result_str.lower() and
                                  ("username" in result_str.lower() or "password" in result_str.lower() or
                                   "email" in result_str.lower() or "sign in" in result_str.lower())):
                                print("🔐 Login form detected! Auto-filling credentials...")
                                print("   Using configured username and password")

                                try:
                                    # Use JSON literals so credential text cannot break the JS string.
                                    username_json = json.dumps(credentials.get("username", ""))
                                    password_json = json.dumps(credentials.get("password", ""))
                                    fill_script = f"""
                                    () => {{
                                        let filled = 0;

                                        // Find and fill username/email field
                                        let usernameInput = document.querySelector('input[name="username"]') ||
                                                           document.querySelector('input[name="email"]') ||
                                                           document.querySelector('input[type="email"]') ||
                                                           document.querySelector('input[type="text"]') ||
                                                           document.querySelector('input[name*="user"]');
                                        if (usernameInput) {{
                                            usernameInput.focus();
                                            usernameInput.value = {username_json};
                                            usernameInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
                                            usernameInput.dispatchEvent(new Event('change', {{ bubbles: true }}));
                                            filled++;
                                        }}

                                        // Find and fill password field
                                        let passwordInput = document.querySelector('input[type="password"]') ||
                                                           document.querySelector('input[name*="pass"]');
                                        if (passwordInput) {{
                                            passwordInput.focus();
                                            passwordInput.value = {password_json};
                                            passwordInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
                                            passwordInput.dispatchEvent(new Event('change', {{ bubbles: true }}));
                                            filled++;
                                        }}

                                        return {{ filled: filled, username: usernameInput ? 'filled' : 'not found', password: passwordInput?.value ? '***' : 'not found' }};
                                    }}
                                    """

                                    fill_result = await tools_dict["browser_evaluate"].ainvoke({
                                        "function": fill_script
                                    })
                                    print(f"✓ Auto-fill result: {fill_result}")
                                    
                                    # Take snapshot to confirm
                                    snapshot_result = await tools_dict["browser_snapshot"].ainvoke({})
                                    result_str = str(snapshot_result)
                                    result_for_llm = compressor.compress(
                                        result_str,
                                        site_type=site_type,
                                        max_chars=max_snapshot_chars,
                                        max_products=max_prod,
                                    )
                                    print(f"✓ Login form auto-filled successfully!")
                                    result_for_llm += "\n\n✓ CREDENTIALS AUTO-FILLED.\n\nNow click 'Log me in' button to complete login."
                                    
                                except Exception as e:
                                    print(f"⚠ Auto-fill failed: {e}")

                    # ── WALL STREET SURVIVOR: AUTO-DETECT SEARCH FIELD ────────────────────────────
                    # When on Quotes page, help the agent find and use the stock search field
                    if "wallstreetsurvivor" in (start_url or "").lower() and action_name == "browser_snapshot":
                        # Check if we're on the Quotes page (where search happens)
                        is_quotes_page = (
                            "/quotes/" in (start_url or "").lower() or
                            "quotes" in result_str.lower()
                        )

                        # Detect if snapshot is showing iframe content (Google Ads) instead of main page
                        is_iframe_content = (
                            "iframe" in result_str.lower() and
                            ("googleadservices" in result_str.lower() or "pagead" in result_str.lower() or
                             "activez votre compte" in result_str.lower())
                        )

                        if is_iframe_content:
                            print("⚠️  Snapshot showing iframe (ads) - using browser_evaluate instead")
                            result_for_llm += (
                                "\n\n⚠️  SNAPSHOT ISSUE: The snapshot is showing Google Ads iframe content.\n"
                                "The main page elements are NOT visible in the snapshot.\n\n"
                                "SOLUTION: Use browser_evaluate to interact with the main page directly:\n\n"
                                "To find and click the search field:\n"
                                "ACTION: browser_evaluate\n"
                                "ACTION_INPUT: {\"function\": \"() => {\n"
                                "  const searchInput = document.querySelector('.qmod-symbollookup, input[placeholder*=\\'Search\\'], input[placeholder*=\\'symbol\\']');\n"
                                "  if(searchInput) { searchInput.click(); searchInput.focus(); return 'search field focused'; }\n"
                                "  return 'search field not found';\n"
                                "}\"}\n\n"
                                "To type NVDA character by character (triggers autocomplete):\n"
                                "ACTION: browser_evaluate\n"
                                "ACTION_INPUT: {\"function\": \"() => {\n"
                                "  const searchInput = document.querySelector('.qmod-symbollookup');\n"
                                "  if(!searchInput) return 'not found';\n"
                                "  searchInput.value = '';\n"
                                "  ['N','V','D','A'].forEach(c => {\n"
                                "    searchInput.dispatchEvent(new KeyboardEvent('keydown', {key: c, bubbles: true}));\n"
                                "    searchInput.value += c;\n"
                                "    searchInput.dispatchEvent(new KeyboardEvent('keyup', {key: c, bubbles: true}));\n"
                                "    searchInput.dispatchEvent(new Event('input', {bubbles: true}));\n"
                                "  });\n"
                                "  return 'NVDA typed';\n"
                                "}\"}\n\n"
                                "After typing, wait 1500ms then snapshot to see dropdown results.\n"
                                "DO NOT rely on snapshot refs for the search field - use browser_evaluate!\n"
                            )

                        if is_quotes_page and not is_iframe_content:
                            # Detect if search field is visible but not yet used
                            has_search_field = (
                                "search for a symbol" in result_str.lower() or
                                "search for a stock" in result_str.lower() or
                                "symbol" in result_str.lower()
                            )

                            if has_search_field:
                                print("🔍 Wall Street Survivor search field detected on Quotes page")
                                print("   ℹ️  Reminding agent to use visible typing and dropdown selection")
                                result_for_llm += (
                                    "\n\n⚠️  IMPORTANT: To search for a stock symbol on the Quotes page:\n"
                                    "1) Click the visible search field\n"
                                    "2) Type the symbol visibly using keyboard input\n"
                                    "3) Wait for the autocomplete dropdown to appear\n"
                                    "4) Take a snapshot to capture the visible suggestions\n"
                                    "5) Click the matching result from the dropdown\n"
                                    "Do NOT use browser_evaluate to inject the symbol value directly.\n"
                                )

                    # ── WALL STREET SURVIVOR: AUTO-DETECT POPUPS/MODALS ────────────────────────────
                    # Detect and handle common popups that block interaction
                    if "wallstreetsurvivor" in (start_url or "").lower() and action_name in ("browser_snapshot", "browser_navigate", "browser_click"):
                        # Check for "Class Access Barrier" modal
                        has_class_modal = (
                            "class" in result_str.lower() and
                            ("barrier" in result_str.lower() or "access" in result_str.lower() or "create" in result_str.lower())
                        )

                        # Check for tour/welcome modal (jQuery UI dialog)
                        has_tour_modal = (
                            "tour" in result_str.lower() or "welcome" in result_str.lower() or
                            "ui-dialog" in result_str.lower() or "overlay" in result_str.lower()
                        )

                        # Check for sticky footer or ad overlays
                        has_sticky_footer = "stick" in result_str.lower() or "aym" in result_str.lower()

                        if has_class_modal:
                            print("🚨 Wall Street Survivor 'Class Access Barrier' modal detected!")
                            result_for_llm += (
                                "\n\n⚠️  ACTION REQUIRED: Class Access Barrier modal detected!\n"
                                "IMMEDIATE STEPS:\n"
                                "1. browser_snapshot to find the 'Create Class' button ref\n"
                                "2. browser_click on 'Create Class' button\n"
                                "3. If a form appears, browser_type a random class name (e.g., 'TestClass123')\n"
                                "4. browser_click the Submit/Create button\n"
                                "5. After modal closes, continue with the main scenario\n"
                            )

                        if has_tour_modal or has_sticky_footer:
                            print("⚠️  Modal/overlay detected - dismissing with Escape or evaluate")
                            # Provide specific instructions for modal dismissal
                            result_for_llm += (
                                "\n\n⚠️  MODAL/OVERLAY DETECTED - TRY THESE IN ORDER (MAX 3 STEPS TOTAL):\n"
                                "1. FIRST: browser_press_key {\"key\": \"Escape\"}\n"
                                "2. If still blocked: browser_evaluate {\"function\": \"() => {\n"
                                "     const closeBtn = document.querySelector('.ui-dialog-titlebar-close, .close, [aria-label*=close]');\n"
                                "     if(closeBtn) { closeBtn.click(); return 'done'; }\n"
                                "     document.querySelector('.ui-widget-overlay')?.click();\n"
                                "     return 'overlay';\n"
                                "   }\"}\n"
                                "3. If STILL blocked after 2 attempts: IGNORE and proceed to main task!\n"
                                "   → Navigate directly: browser_navigate {\"url\": \"https://app.wallstreetsurvivor.com/quotes/quotesv2\"}\n"
                                "   → The modal will be gone on the new page\n"
                                "⛔ DO NOT waste >3 steps on modal - NAVIGATE AWAY if stuck!\n"
                            )

                    # ── Parasitic cookie tab detection ────────────────────────────
                    # Close cookiebot.com or similar parasite tabs that open after clicks
                    if action_name == "browser_click":
                        if "cookiebot.com" in result_str.lower():
                            print("🪤 Parasitic cookie tab detected — closing...")
                            try:
                                if "browser_tabs" in tools_dict:
                                    await tools_dict["browser_tabs"].ainvoke({"action": "close", "index": 1})
                                    print("✓ Cookie tab closed")
                            except Exception as e:
                                print(f"⚠ Failed to close cookie tab: {e}")

                        # Booking frequently opens hotel cards in a new tab; switch automatically.
                        if "booking.com" in (start_url or "").lower() and "browser_tabs" in tools_dict:
                            try:
                                tabs_result = await tools_dict["browser_tabs"].ainvoke({"action": "list"})
                                tabs_text = str(tabs_result)
                                tab_indexes = [int(m) for m in _re.findall(r'\b(\d+):\s*(?:\(current\))?', tabs_text)]
                                if tab_indexes:
                                    target_idx = max(tab_indexes)
                                    switched = False
                                    for action in ("select", "switch"):
                                        try:
                                            await tools_dict["browser_tabs"].ainvoke({"action": action, "index": target_idx})
                                            switched = True
                                            break
                                        except Exception:
                                            continue
                                    if switched and target_idx > 0:
                                        print(f"✓ Switched to newly opened tab {target_idx}")
                            except Exception as e:
                                print(f"⚠ Booking tab auto-switch skipped: {e}")

                    # ── Detect unchanged snapshots after scroll ────────────────────────────
                    if action_name in ("browser_evaluate", "browser_snapshot"):
                        if result_for_llm == _last_compressed:
                            result_for_llm += "\nPage unchanged after scroll. Stop scrolling, use visible refs above."
                        else:
                            _last_compressed = result_for_llm

                    # ── Dropdown detection & auto-close ────────────────────────────
                    # If browser_navigate or browser_click opened a dropdown, close it
                    if action_name in ("browser_navigate", "browser_click"):
                        has_dropdown = "dropdown" in result_str.lower()
                        url_has_anchor = False
                        if action_name == "browser_navigate":
                            url_match = _re.search(r"Page URL:\s*(\S+)", result_str)
                            if url_match:
                                url_has_anchor = "#" in url_match.group(1)

                        if clicked_combobox_option:
                            has_dropdown = False
                            url_has_anchor = False

                        if has_dropdown or url_has_anchor:
                            print("🔽 Dropdown detected — auto-closing with Escape...")
                            try:
                                if "browser_press_key" in tools_dict:
                                    await tools_dict["browser_press_key"].ainvoke({"key": "Escape"})
                                    # Take snapshot after closing dropdown
                                    snap_after_close = await session.call_tool("browser_snapshot", {})
                                    snap_str_after = str(snap_after_close)
                                    result_for_llm = compressor.compress(
                                        snap_str_after,
                                        site_type=site_type,
                                        max_chars=max_snapshot_chars,
                                        max_products=max_prod,
                                    )
                                    structured_ui_state = self._build_structured_ui_state(snap_str_after)
                                    if structured_ui_state:
                                        result_for_llm += "\n\n" + structured_ui_state
                                    # Detect unchanged snapshots after dropdown close
                                    if result_for_llm == _last_compressed:
                                        result_for_llm += "\nPage unchanged after scroll. Stop scrolling, use visible refs above."
                                    else:
                                        _last_compressed = result_for_llm
                                    print("✓ Escape pressed and snapshot refreshed")
                            except Exception as e:
                                print(f"⚠ Auto-close dropdown failed: {e}")

                    # After a scroll action, wait 2s then auto-take a snapshot
                    # so the LLM sees updated products without a separate step.
                    if action_name == "browser_evaluate" and any(
                        kw in str(action_input.get("function", ""))
                        for kw in ("scrollBy", "scrollTo")
                    ):
                        import asyncio as _asyncio_scroll
                        await _asyncio_scroll.sleep(2)
                        print("📸 Auto-snapshot after scroll...")
                        snap_result = await session.call_tool("browser_snapshot", {})
                        snap_str = str(snap_result)
                        compressed = compressor.compress(
                            snap_str,
                            site_type=site_type,
                            max_chars=max_snapshot_chars,
                            max_products=max_prod,
                        )
                        structured_ui_state = self._build_structured_ui_state(snap_str)
                        if structured_ui_state:
                            compressed += "\n\n" + structured_ui_state
                        compressed = _cap_text(
                            compressed,
                            scroll_observation_max_chars,
                            "scroll observation truncated",
                        )
                        if (
                            open_combobox_option_refs
                            and self._observation_is_option_only(snap_str)
                            and "browser_press_key" in tools_dict
                        ):
                            print("↩ Open dropdown trap detected after scroll — closing it and refreshing full page state...")
                            await tools_dict["browser_press_key"].ainvoke({"key": "Escape"})
                            snap_after_escape = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_after_escape)
                            compressed = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            )
                            structured_ui_state = self._build_structured_ui_state(snap_str)
                            if structured_ui_state:
                                compressed += "\n\n" + structured_ui_state
                            compressed = _cap_text(
                                compressed,
                                scroll_observation_max_chars,
                                "scroll observation truncated",
                            )
                            compressed += (
                                "\n\nDROPDOWN RECOVERY: The previous observation only showed open options. "
                                "The dropdown was closed automatically so you can continue using fresh visible form-field refs."
                            )
                            latest_page_observation_text = snap_str
                            open_combobox_trigger_ref = None
                            open_combobox_repeat_count = 0
                            open_combobox_option_refs = set()
                        # Detect unchanged snapshots after scroll
                        if compressed == _last_compressed:
                            compressed += "\nPage unchanged after scroll. Stop scrolling, use visible refs above."
                        else:
                            _last_compressed = compressed
                        action_name = "browser_snapshot"
                        # For prudent buyer: track cheapest across all scrolls,
                        # send only a compact summary instead of the full table
                        if vitesse != "rapide":
                            import re as _re2
                            def _extract_price_value(_label: str) -> float:
                                nums = _re2.findall(r'\d+(?:[.,]\d+)?', _label)
                                if not nums:
                                    return float("inf")
                                return float(nums[0].replace(',', '.'))

                            for _m in _re2.finditer(
                                r'- (.+?) \| ([^|]+?) \| View ref=(e\d+)', compressed
                            ):
                                _price_label = _m.group(2).strip()
                                _price_value = _extract_price_value(_price_label)
                                if not cheapest_product or _price_value < cheapest_product["price_value"]:
                                    cheapest_product = {
                                        "name": _m.group(1),
                                        "price_value": _price_value,
                                        "price_label": _price_label,
                                        "ref": _m.group(3),
                                    }
                            _count = len(_re2.findall(r'- .+ \| [^|]+ \| View ref=e\d+', compressed))
                            if cheapest_product:
                                _header = compressed.split("PRODUCTS:")[0].strip()
                                result_for_llm = (
                                    (_header + "\n" if _header else "") +
                                    f"PRODUCTS: {_count} loaded so far.\n"
                                    f"CHEAPEST SO FAR: {cheapest_product['name']} "
                                    f"| {cheapest_product['price_label']} "
                                    f"| View ref={cheapest_product['ref']}\n"
                                    "Scroll again to load more, or click View ref if bottom reached."
                                )
                                print(f"💰 Cheapest so far: {cheapest_product['price_label']} — {cheapest_product['name']}")
                            else:
                                result_for_llm = compressed
                        else:
                            result_for_llm = compressed

                    print(f"📤 Tool result prepared ({len(result_str)} chars -> {len(result_for_llm)} compressed)")

                    if not _skip_tool_execution and action_name == "browser_type" and isinstance(action_input, dict):
                        typed_text = str(action_input.get("text") or action_input.get("value") or "").strip()
                        typed_ref = str(
                            action_input.get("ref")
                            or action_input.get("target")
                            or action_input.get("selector")
                            or current_ref
                            or ""
                        ).strip()
                        typed_label = (current_label_raw or "").strip()
                        if not typed_label and typed_ref and latest_page_observation_text:
                            typed_label = self._extract_visible_ref_labels(latest_page_observation_text).get(typed_ref, "")
                        if typed_text and typed_ref:
                            label_part = f' "{typed_label}"' if typed_label else ""
                            display_text = str(_redact_runtime_secrets(typed_text, credentials))
                            if "password" in typed_label.lower():
                                display_text = "__PERSONA_PASSWORD__"
                            display_text = display_text if len(display_text) <= 120 else display_text[:117] + "..."
                            if "password" not in typed_label.lower():
                                typed_field_values[typed_ref] = {
                                    "label": typed_label or typed_ref,
                                    "value": typed_text,
                                }
                                if strict_done and verification_state.get("profile_kind") == "create":
                                    field_label = self._clean_verification_label(typed_label or typed_ref)
                                    if field_label and not any(token in field_label.lower() for token in ("search", "filter")):
                                        verification_state["pre_submit_values"] = self._merge_field_values(
                                            verification_state.get("pre_submit_values") or [],
                                            [{
                                                "label": field_label,
                                                "value": typed_text,
                                                "control_type": "textbox",
                                                "required": "*" in typed_label,
                                            }],
                                        )
                                if (
                                    strict_done
                                    and verification_state.get("profile_kind") == "create"
                                    and re.search(r"\b(project|form)\s+name\b", typed_label.lower())
                                ):
                                    verification_state["created_record_name"] = typed_text
                            result_for_llm += (
                                "\n\nINPUT VALUE ECHO: browser_type completed for"
                                f"{label_part} ref={typed_ref} with value=\"{display_text}\". "
                                "Treat this textbox as filled and move to the next required field unless a later validation error says it is empty."
                            )

                    objective_reached = False
                    observed = f"{result_str}\n{result_for_llm}".lower()
                    current_url_for_success = ""
                    url_match = _re.search(r"page url:\s*(\S+)", observed)
                    if url_match:
                        current_url_for_success = url_match.group(1)
                    elif result_str.startswith("URL:"):
                        url_match = _re.search(r"URL:\s*(\S+)", result_str)
                        if url_match:
                            current_url_for_success = url_match.group(1)

                    if strict_done and verification_state.get("profile_kind") == "purchase":
                        if _re.search(r"added to cart|product has been added|successfully added", observed):
                            verification_state["added_to_cart_seen"] = True

                        in_cart_page = False
                        if current_url_for_success:
                            current_url = current_url_for_success
                            in_cart_page = bool(_re.search(r"view_cart|cart\.html|/cart|checkout", current_url))
                        if in_cart_page:
                            verification_state["cart_page_seen"] = True

                        if in_cart_page:
                            has_price = _re.search(r"(?:rs\.?|usd|eur|gbp|\$|€|£)\s*[\d.,]+", observed)
                            has_cart_terms = _re.search(
                                r"shopping cart|checkout|place order|remove|delete|qty|quantity|total",
                                observed,
                            )
                            if has_price and has_cart_terms:
                                verification_state["cart_item_seen"] = True

                        objective_reached = (
                            verification_state["cart_page_seen"]
                            and (
                                verification_state["added_to_cart_seen"]
                                or verification_state["cart_item_seen"]
                            )
                        )
                    if strict_done:
                        verification_action_input = action_input
                        if isinstance(action_input, dict) and current_label_raw:
                            verification_action_input = dict(action_input)
                            verification_action_input["_visible_label"] = current_label_raw
                        objective_reached = self._update_objective_verification(
                            verification_state,
                            result_str=result_str,
                            result_for_llm=result_for_llm,
                            action_name=action_name,
                            action_input=verification_action_input,
                        ) or objective_reached

                    create_detail_success = bool(
                        verification_state.get("profile_kind") == "create"
                        and current_url_for_success
                        and ActionExecutor._looks_like_detail_url(current_url_for_success)
                        and (
                            self._looks_like_commit_click_text(json.dumps(action_input, ensure_ascii=False))
                            or re.search(r"\b(?:saved|published|submitted|created)\b", observed)
                        )
                    )
                    if create_detail_success:
                        objective_reached = True

                except Exception as e:
                    error_text = str(e)
                    if "intercepts pointer events" in error_text:
                        recovered = False
                        # Try to close blocking overlays automatically (common on many sites).
                        try:
                            if "browser_press_key" in tools_dict:
                                await tools_dict["browser_press_key"].ainvoke({"key": "Escape"})
                                recovered = True
                        except Exception:
                            pass

                        try:
                            snap_after_escape = await session.call_tool("browser_snapshot", {})
                            snap_text = str(snap_after_escape)
                            close_btn = _re.search(
                                r'button\s+"[^"]*[Cc]lose[^"]*"\s*\[ref=(e\d+)\]',
                                snap_text,
                            )
                            if close_btn and "browser_click" in tools_dict:
                                await tools_dict["browser_click"].ainvoke({"ref": close_btn.group(1)})
                                recovered = True
                        except Exception:
                            pass

                        # If recovery succeeded, retry the same click once automatically.
                        retried = False
                        if recovered and action_name == "browser_click":
                            try:
                                retry_result = await tools_dict[action_name].ainvoke(action_input)
                                retried = True

                                retry_str = None
                                if isinstance(retry_result, list):
                                    text_parts = []
                                    for item in retry_result:
                                        if isinstance(item, dict) and 'text' in item:
                                            text_parts.append(item['text'])
                                        elif hasattr(item, 'text'):
                                            text_parts.append(item.text)
                                        else:
                                            text_parts.append(str(item))
                                    retry_str = '\n'.join(text_parts)
                                elif hasattr(retry_result, 'text'):
                                    retry_str = retry_result.text
                                elif isinstance(retry_result, str):
                                    retry_str = retry_result
                                else:
                                    retry_str = str(retry_result)

                                result_str = retry_str
                                result_for_llm = retry_str[:1500]
                                if len(retry_str) > 1500:
                                    result_for_llm += "\n... (truncated)"
                                print("✅ Click succeeded after overlay auto-recovery retry")
                            except Exception as retry_err:
                                result_for_llm = (
                                    f"TOOL ERROR: Click blocked by overlay and retry failed: {retry_err}\n"
                                    "Close overlay (Escape/close), take browser_snapshot, then choose a non-blocked ref."
                                )

                        if not retried:
                            result_for_llm = (
                                f"TOOL ERROR: Click blocked by overlay.\n"
                                f"Auto-recovery attempted: {'success' if recovered else 'failed'}.\n"
                                "If a modal/dialog is open, close it first (Escape or close button), then retry the previous action.\n"
                                "Use browser_snapshot to refresh refs before retrying."
                            )
                    else:
                        if (
                            action_name == "browser_select_option"
                            and "not a <select> element" in error_text.lower()
                        ):
                            trigger_ref = ""
                            if isinstance(action_input, dict):
                                trigger_ref = str(action_input.get("ref") or action_input.get("target") or "").strip()
                            desired_values = []
                            if isinstance(action_input, dict):
                                raw_values = action_input.get("values") or []
                                if isinstance(raw_values, list):
                                    desired_values = [str(v).strip() for v in raw_values if str(v).strip()]
                            desired_text = ", ".join(desired_values) if desired_values else "the desired option"
                            recovery_note = (
                                "TOOL ERROR: browser_select_option was used on a custom combobox/button, not a native <select> element.\n"
                                f"The field trigger ref is {trigger_ref or 'unknown'}.\n"
                                "Recovery strategy:\n"
                                "1. Click the combobox trigger ref exactly once to open the options.\n"
                                "2. Inspect the visible option refs.\n"
                                f"3. Click the option matching {desired_text} if it is truly visible.\n"
                                "4. If that label is not visible, choose only from the currently visible option labels. Do NOT invent a replacement label.\n"
                                "Do NOT retry browser_select_option on this same control unless a native <select> becomes visible."
                            )
                            if trigger_ref and "browser_click" in tools_dict:
                                try:
                                    await tools_dict["browser_click"].ainvoke({"ref": trigger_ref, "target": trigger_ref})
                                    snap_after_open = await session.call_tool("browser_snapshot", {})
                                    snap_text = str(snap_after_open)
                                    open_combobox_trigger_ref = trigger_ref
                                    open_combobox_repeat_count = 0
                                    option_refs = set(
                                        re.findall(r'-\s+option\s+"[^"]+"\s+ref=(e\d+)', snap_text, flags=re.IGNORECASE)
                                    )
                                    option_refs.update(
                                        re.findall(
                                            r'option\s+"[^"]+"[^\n]*?\[ref=(e\d+)\]',
                                            snap_text,
                                            flags=re.IGNORECASE,
                                        )
                                    )
                                    open_combobox_option_refs = {ref for ref in option_refs if ref != trigger_ref}
                                    result_str = snap_text
                                    latest_page_observation_text = snap_text
                                    result_for_llm = compressor.compress(
                                        snap_text,
                                        site_type=site_type,
                                        max_chars=max_snapshot_chars,
                                        max_products=max_prod,
                                    ) + (
                                        "\n\nCUSTOM COMBOBOX RECOVERY: "
                                        f"trigger ref {trigger_ref} has been opened automatically. "
                                        f"Next action should click the visible option for {desired_text} if it appears. "
                                        "If it does not appear, click one of the currently visible option refs instead. "
                                        "Do NOT invent a new option label and do NOT click the trigger again."
                                    )
                                except Exception as recovery_err:
                                    result_for_llm = f"{recovery_note}\nAuto-open failed: {recovery_err}"
                            else:
                                result_for_llm = recovery_note
                        elif "ref " in error_text.lower() and "not found in the current page snapshot" in error_text.lower():
                            stale_ref_match = _re.search(
                                r"Ref\s+(e\d+)\s+not found in the current page snapshot",
                                error_text,
                                flags=_re.IGNORECASE,
                            )
                            stale_ref = stale_ref_match.group(1) if stale_ref_match else current_ref
                            if stale_ref:
                                stale_refs.add(stale_ref)
                            try:
                                snap_after_stale = await session.call_tool("browser_snapshot", {})
                                snap_text = str(snap_after_stale)
                                result_str = snap_text
                                result_for_llm = compressor.compress(
                                    snap_text,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                ) + (
                                    "\n\nSTALE REF RECOVERY: ref "
                                    f"{stale_ref or 'unknown'} is no longer valid in the current snapshot. "
                                    "Do NOT reuse it. Choose a fresh visible ref from this updated page state."
                                )
                            except Exception as recovery_err:
                                result_for_llm = (
                                    f"TOOL ERROR: {e}\n"
                                    f"Ref {stale_ref or 'unknown'} is stale. "
                                    f"Auto-snapshot recovery failed: {recovery_err}\n"
                                    "Use browser_snapshot for fresh refs and do not reuse the stale ref."
                                )
                        elif (
                            action_name == "browser_type"
                            and "not an <input>" in error_text.lower()
                        ):
                            target_ref = ""
                            if isinstance(action_input, dict):
                                target_ref = str(action_input.get("ref") or action_input.get("target") or "").strip()
                            target_label = ""
                            if target_ref and latest_page_observation_text:
                                target_label = self._extract_visible_ref_labels(latest_page_observation_text).get(target_ref, "")
                            if (
                                self._looks_like_builder_palette_label(target_label)
                                or (last_builder_palette_ref and target_ref == last_builder_palette_ref)
                            ):
                                try:
                                    snap_after_builder_type = await session.call_tool("browser_snapshot", {})
                                    snap_text = str(snap_after_builder_type)
                                    latest_page_observation_text = snap_text
                                    post_add_markers = self._builder_content_added_markers(snap_text)
                                    effective_label = target_label or last_builder_palette_label or target_ref or "the selected control"
                                    if post_add_markers:
                                        builder_content_added_seen = True
                                        builder_palette_inspection_pending = False
                                        result_for_llm = compressor.compress(
                                            snap_text,
                                            site_type=site_type,
                                            max_chars=max_snapshot_chars,
                                            max_products=max_prod,
                                        ) + (
                                            "\n\nBUILDER TYPE ERROR RECOVERY: "
                                            f"{effective_label} is a builder palette control, not an editable field. "
                                            "A builder item appears to have been added successfully because these controls are visible: "
                                            + ", ".join(post_add_markers)
                                            + ". Do NOT type into the palette card. Continue with the newly added builder item, remaining required fields, or publish."
                                        )
                                    else:
                                        builder_palette_inspection_pending = True
                                        result_for_llm = compressor.compress(
                                            snap_text,
                                            site_type=site_type,
                                            max_chars=max_snapshot_chars,
                                            max_products=max_prod,
                                        ) + (
                                            "\n\nBUILDER TYPE ERROR RECOVERY: "
                                            f"{effective_label} is a builder palette control, not an editable field. "
                                            "Do NOT retry browser_type on the same ref. Inspect the updated builder area and use only newly visible editable controls."
                                        )
                                    result_str = snap_text
                                except Exception as recovery_err:
                                    result_for_llm = (
                                        f"TOOL ERROR: {e}\n"
                                        f"Builder-type recovery failed: {recovery_err}\n"
                                        "Do NOT retry browser_type on the same non-editable control. Use browser_snapshot and inspect newly visible builder controls."
                                    )
                            else:
                                result_for_llm = (
                                    f"TOOL ERROR: {e}\n"
                                    "The chosen ref is not editable. Do not type into page containers such as body, generic wrappers, tables, or palette cards. "
                                    "Use browser_snapshot to find a labeled visible textbox, textarea, combobox, or contenteditable field instead of retrying browser_type on the same ref."
                                )
                        else:
                            result_for_llm = (
                                f"TOOL ERROR: {e}\n"
                                "Hint: if ref not found, use browser_snapshot for fresh refs."
                            )
                    result_str = result_for_llm
                    print(f"❌ Tool error: {e}")

                result_for_llm = _cap_text(
                    _redact_runtime_secrets(result_for_llm, credentials),
                    observation_max_chars,
                    "observation truncated",
                )
                safe_action_input = _redact_runtime_secrets(action_input, credentials)

                with langfuse_observation(
                    f"tool.{action_name}",
                    as_type="tool",
                    input={
                        "step": step + 1,
                        "action": action_name,
                        "action_input": _redact_observability_payload(safe_action_input),
                        "skip_tool_execution": _skip_tool_execution,
                    },
                    metadata={
                        "result_chars": len(result_str or ""),
                        "compressed_chars": len(result_for_llm or ""),
                    },
                ) as tool_observation:
                    langfuse_update_observation(
                        tool_observation,
                        output=_short_observability_text(result_for_llm, limit=2500),
                        level="ERROR" if str(result_for_llm or "").startswith("TOOL ERROR") else "DEFAULT",
                        status_message=(
                            _short_observability_text(result_for_llm, limit=500)
                            if str(result_for_llm or "").startswith("TOOL ERROR")
                            else None
                        ),
                    )

                # BROWSER USE INTEGRATION — START
                # Take screenshot on key steps to give LLM visual context
                # Only on steps that change page content meaningfully
                visual_steps = (
                    "browser_navigate",
                    "browser_snapshot",
                    "browser_click",
                    "browser_type",
                )
                should_capture_vision = bool(
                    _use_observation_images
                    and action_name in visual_steps
                    and vision_every_n_steps > 0
                    and (
                        action_name == "browser_navigate"
                        or ((step + 1) % vision_every_n_steps == 0)
                    )
                )
                if should_capture_vision:
                    try:
                        # Try Browser Use first (preferred for screenshots)
                        if bu_browser is not None:
                            try:
                                self._last_screenshot = await self._capture_sandbox_screenshot(bu_browser)
                                if self._last_screenshot:
                                    print(f"👁️  Vision: screenshot captured ")
                            except Exception as e:
                                print(f"⚠ Browser Use screenshot failed: {e}")
                                self._last_screenshot = None
                        # Fallback to MCP Playwright if Browser Use unavailable
                        elif "browser_take_screenshot" in tools_dict:
                            try:
                                screenshot_result = await session.call_tool("browser_take_screenshot", {})
                                screenshot_str = str(screenshot_result)
                                # Extract base64 from common return formats
                                if "base64," in screenshot_str:
                                    self._last_screenshot = screenshot_str.split("base64,")[-1].strip("'\"")
                                elif len(screenshot_str) > 100 and not screenshot_str.startswith("["):
                                    self._last_screenshot = screenshot_str.strip("'\"")
                                if self._last_screenshot:
                                    print(f"👁️  Vision: screenshot captured (MCP)")
                            except Exception as e:
                                print(f"⚠ MCP screenshot failed: {e}")
                                self._last_screenshot = None
                    except Exception as e:
                        print(f"⚠ Screenshot capture error: {e}")
                        self._last_screenshot = None
                else:
                    self._last_screenshot = None
                # BROWSER USE INTEGRATION — END

                # ── Sliding window: compress old observations ──
                # Keep system msg + last 6 messages in full;
                # truncate older ones to save tokens
                if len(messages) > 6:
                    for i in range(1, len(messages) - 6):
                        msg = messages[i]
                        content = msg.content if hasattr(msg, 'content') else str(msg)
                        if len(content) > 100:
                            short = content[:80] + "..."
                            if isinstance(msg, AIMessage):
                                messages[i] = AIMessage(content=short)
                            elif isinstance(msg, HumanMessage):
                                messages[i] = HumanMessage(content=short)

                # ── Feed observation back ──────────────────────
                # BROWSER USE INTEGRATION — START
                if strict_done and verification_state.get("profile_kind") == "create":
                    requirements = self._create_post_submit_requirements(verification_state)
                    if verification_state.get("created_record_name") and not requirements.get("record_name"):
                        requirements = dict(requirements)
                        requirements["record_name"] = verification_state.get("created_record_name", "")
                    if (
                        requirements.get("required")
                        and verification_state.get("submit_action_seen")
                        and not verification_state.get("post_submit_evidence_seen")
                    ):
                        result_for_llm += self._create_post_submit_guidance(requirements)
                        result_for_llm = _cap_text(
                            result_for_llm,
                            observation_max_chars,
                            "observation truncated",
                        )

                observation_text = (
                    f"OBSERVATION ({action_name}):\n"
                    f"{result_for_llm}\n\n"
                    + (self._strict_done_status_text(verification_state) if strict_done else "")
                    + "Next?"
                )
                # VISION MODE — START
                vision_image_attached = False
                if self._last_screenshot and should_capture_vision:
                    messages.append(HumanMessage(
                        content=[
                            {"type": "text", "text": observation_text},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{self._last_screenshot}"
                                },
                            },
                        ]
                    ))
                    _current_llm = self.vision_llm
                    vision_image_attached = True
                else:
                    messages.append(HumanMessage(content=observation_text))
                    _current_llm = self.llm
                # VISION MODE — END
                # BROWSER USE INTEGRATION — END

                steps_detail.append({
                    "step": step + 1,
                    "thought": _redact_runtime_secrets(ai_text, credentials),
                    "action": action_name,
                    "input": safe_action_input,
                    "vision_image_attached": vision_image_attached,
                    "result_state_key": ActionExecutor._stable_result_state_key(result_str),
                    "result_preview": result_for_llm[:1000],
                })

                if objective_reached and (strict_done or verification_state.get("profile_kind") == "create"):
                    print("✅ Objective reached from observations — stopping run")
                    if "browser_close" in tools_dict:
                        try:
                            await tools_dict["browser_close"].ainvoke({})
                        except Exception:
                            pass
                    await _close_sandbox_if_needed()
                    return {
                        "status": "completed",
                        "response": "Objective reached",
                        "steps": step + 1,
                        "steps_detail": steps_detail,
                    }

                step += 1

            # Max steps reached
            print(f"\n⏱️ Reached maximum steps ({max_steps})")
            # BROWSER USE INTEGRATION — START
            await _close_sandbox_if_needed()
            # BROWSER USE INTEGRATION — END
            if (
                strict_done
                and verification_state.get("profile_kind") == "create"
                and verification_state.get("submit_action_seen")
                and not verification_state.get("post_submit_evidence_seen")
            ):
                return {
                    "status": "verification_incomplete",
                    "response": "Save was attempted, but required post-save evidence was not collected.",
                    "steps": max_steps,
                    "steps_detail": steps_detail,
                }
            return {
                "status": "max_steps_reached",
                "response": "Max steps reached",
                "steps": max_steps,
                "steps_detail": steps_detail,
            }
