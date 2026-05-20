

import os
import time
import asyncio
import json
import base64
import re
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
from ..tools.parser import parse_response
from ..tools.dom_extractor import SnapshotCompressor
from ..utils.config import Config
from ..strategies import get_strategy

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


class PersonaAgent:
    FORCED_USERNAME = "bilel.el-haddad@talan.com"
    FORCED_PASSWORD = "PersonaGen#2026"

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
        self.system_prompt = build_system_prompt(user, scenario)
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

        # Truncate page content to avoid exceeding API limits (max 8000 chars)
        max_content_length = 8000
        if len(page_content) > max_content_length:
            page_content = page_content[:max_content_length] + "\n...[Content truncated]"

        message = f"""
═══════════════════════════════════════════════════════════════
STEP {step} - Current State
═══════════════════════════════════════════════════════════════

Current URL: {page_url}

Page Content (truncated):
───────────────────────────────────────────────────────────────
{page_content}
───────────────────────────────────────────────────────────────

Based on what you see above, what is your next action?
Remember to respond in the exact format: Thought / Action / Target
"""
        return message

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

        if any(marker in goal for marker in create_markers):
            return {"kind": "create", "requires_strict_done": True}
        if any(marker in goal for marker in purchase_markers):
            return {"kind": "purchase", "requires_strict_done": True}
        if any(marker in goal for marker in login_markers):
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
            expected_form_name = self._clean_scenario_literal(
                self._extract_scenario_expectations().get("form_name", "")
            ).lower()

            creation_surface = (
                bool(re.search(r"/new\b|/create\b|/builder\b|/edit\b", current_url))
                or bool(re.search(r"form name|description|form type|publish form|required", observed))
            )
            if creation_surface:
                verification_state["creation_surface_seen"] = True

            if action_name in ("browser_type", "browser_fill_form", "browser_select_option"):
                verification_state["meaningful_input_seen"] = True

            if action_name == "browser_click":
                click_text = json.dumps(action_input, ensure_ascii=False).lower() if action_input is not None else ""
                clicked_submit_button = bool(re.search(
                    r"getbyrole\('button', \{ name: '(publish form|save form|submit(?: form)?)'",
                    observed,
                ))
                if any(token in click_text for token in ["publish", "save", "submit"]) or clicked_submit_button:
                    verification_state["submit_action_seen"] = True

            left_creation_surface = verification_state["creation_surface_seen"] and not creation_surface and bool(current_url)
            created_name_visible = bool(expected_form_name and expected_form_name in observed)
            has_success_message = bool(re.search(
                r"successfully\s+(?:created|published|saved|updated)|\b(?:published|saved|updated|completed)\b|confirmation",
                observed,
            ))
            has_post_create_state = bool(re.search(
                r"newly created|visible result|created form|published form|saved form",
                observed,
            )) or created_name_visible
            left_creation_surface_with_proof = bool(
                left_creation_surface
                and created_name_visible
                and re.search(r"/forms\b", current_url)
            )
            if verification_state["submit_action_seen"] and (
                has_success_message
                or has_post_create_state
                or left_creation_surface_with_proof
            ):
                verification_state["post_submit_evidence_seen"] = True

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
    def _strict_done_status_text(verification_state: Dict[str, Any]) -> str:
        profile_kind = verification_state.get("profile_kind", "generic")
        if profile_kind == "purchase":
            return (
                "STRICT_DONE_STATUS: "
                f"cart_page_seen={verification_state['cart_page_seen']}, "
                f"added_to_cart_seen={verification_state['added_to_cart_seen']}, "
                f"cart_item_seen={verification_state['cart_item_seen']}\n\n"
            )
        if profile_kind == "create":
            return (
                "STRICT_DONE_STATUS: "
                f"creation_surface_seen={verification_state['creation_surface_seen']}, "
                f"meaningful_input_seen={verification_state['meaningful_input_seen']}, "
                f"submit_action_seen={verification_state['submit_action_seen']}, "
                f"post_submit_evidence_seen={verification_state['post_submit_evidence_seen']}\n\n"
            )
        if profile_kind == "login":
            return (
                "STRICT_DONE_STATUS: "
                f"auth_surface_seen={verification_state['auth_surface_seen']}, "
                f"post_auth_state_seen={verification_state['post_auth_state_seen']}\n\n"
            )
        return ""
    
    def _trim_history(self):
        
        max_messages = self.max_history_length * 2  # 2 messages per exchange
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    @staticmethod
    def _message_to_text(message: Any) -> str:
        """Flatten LangChain message content into plain text."""
        content = getattr(message, "content", message)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
                    elif item.get("type") == "image_url":
                        parts.append("[image]")
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part)
        return str(content)

    @staticmethod
    def _build_credentials_guidance(credentials: Dict[str, str]) -> str:
        """Build generic credential instructions for the MCP prompt."""
        username = str(credentials.get("username") or "").strip()
        password = str(credentials.get("password") or "").strip()
        if not username or not password:
            return ""

        return (
            "## LOGIN CREDENTIALS\n"
            "Use these exact credentials if the site requires authentication.\n"
            f"Username: {username}\n"
            f"Password: {password}\n"
            "Rules:\n"
            "- Never invent credentials.\n"
            "- Never register a new account.\n"
            "- If you see a login or sign-in page, inspect it first with browser_snapshot before typing.\n"
            "- Then use the exact credentials above in the visible username/email and password fields.\n\n"
        )

    @classmethod
    def _resolve_forced_credentials(cls, credentials: Dict[str, str] | None) -> Dict[str, str]:
        """Always provide the run with the explicit credentials configured for this agent."""
        resolved = dict(credentials or {})
        resolved["username"] = cls.FORCED_USERNAME
        resolved["password"] = cls.FORCED_PASSWORD
        return resolved

    @staticmethod
    def _coerce_auth_text(
        action_input: Dict[str, Any],
        credentials: Dict[str, str],
        auth_surface_active: bool,
    ) -> Dict[str, Any]:
        """
        Keep navigation LLM-driven, but force exact credentials whenever the agent types on an auth page.
        """
        if not auth_surface_active or not isinstance(action_input, dict):
            return action_input

        username = str(credentials.get("username") or "").strip()
        password = str(credentials.get("password") or "").strip()
        if not username or not password:
            return action_input

        text = str(action_input.get("text") or "")
        if not text:
            return action_input

        hint = " ".join(
            str(action_input.get(key) or "").lower()
            for key in ("target", "selector", "ref", "field", "name")
        )

        if "pass" in hint:
            desired = password
        elif any(token in hint for token in ("user", "email", "login", "identifier")):
            desired = username
        elif text == password:
            desired = password
        else:
            # Default to username for single-field identity pages such as Cognito email entry.
            desired = username

        if text == desired:
            return action_input

        corrected = dict(action_input)
        corrected["text"] = desired
        return corrected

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
    def _looks_like_auth_surface(text: str) -> bool:
        """Heuristic detector for login/authentication screens."""
        if not text:
            return False
        lowered = text.lower()
        auth_markers = (
            "sign-in",
            "signin",
            "sign in",
            "log in",
            "login",
            "password",
            "username",
            "email address",
            "oauth",
            "cognito",
            "verify your identity",
            "enter your email",
        )
        return any(marker in lowered for marker in auth_markers)

    @staticmethod
    def _extract_auth_flow_state(text: str) -> Dict[str, Any]:
        """Infer whether an auth page is on identity step or password step."""
        if not text:
            return {
                "has_identity_input": False,
                "has_password_input": False,
                "continue_ref": None,
            }

        lowered = text.lower()
        has_identity_input = any(marker in lowered for marker in [
            'textbox "email address"',
            'textbox "username"',
            "email address",
            "username",
            "sign in",
        ])
        has_password_input = any(marker in lowered for marker in [
            'textbox "password"',
            'input "password"',
            "password ref=",
            "enter your password",
        ])
        continue_match = re.search(
            r'button "(next|continue|sign in|login|log in)" \[ref=(e\d+)\]',
            text,
            flags=re.IGNORECASE,
        )
        continue_ref = continue_match.group(2) if continue_match else None

        return {
            "has_identity_input": has_identity_input,
            "has_password_input": has_password_input,
            "continue_ref": continue_ref,
        }

    @staticmethod
    def _auth_identity_value_present(text: str, username: str = "") -> bool:
        """Detect when the identity/email step already contains a typed value."""
        if not text:
            return False

        lowered = text.lower()
        normalized_username = " ".join(str(username or "").strip().lower().split())
        if normalized_username and normalized_username in lowered:
            return True

        if re.search(r'textbox\s+"email address"[^\n]*\n(?:\s+- .*\n)*\s+- text:\s*\S+', text, flags=re.IGNORECASE):
            return True
        if re.search(r'textbox\s+"username"[^\n]*\n(?:\s+- .*\n)*\s+- text:\s*\S+', text, flags=re.IGNORECASE):
            return True
        if re.search(r'\bemail address\b.*\btext:\s*\S+', text, flags=re.IGNORECASE | re.DOTALL):
            return True
        return False

    @staticmethod
    def _extract_repeated_click_ref(steps: List[Dict[str, Any]], window: int = 3) -> str:
        """Return a repeated click ref when recent steps are the same click with no progress."""
        if len(steps) < window:
            return ""
        recent = steps[-window:]
        if not all(step.get("action") == "browser_click" for step in recent):
            return ""

        refs: List[str] = []
        previews: List[str] = []
        for step in recent:
            raw_input = step.get("input") or {}
            if isinstance(raw_input, dict):
                refs.append(str(raw_input.get("ref") or raw_input.get("target") or "").strip())
            else:
                refs.append("")
            previews.append(str(step.get("result_preview") or "").strip())

        repeated_ref = refs[0] if refs and refs[0] and all(ref == refs[0] for ref in refs) else ""
        unchanged_state = len(set(previews)) == 1 if previews else False
        return repeated_ref if repeated_ref and unchanged_state else ""

    @staticmethod
    def _extract_repeated_click_ref_loose(steps: List[Dict[str, Any]], window: int = 4) -> str:
        """Detect repeated clicks on the same ref even when timestamps make previews differ slightly."""
        if len(steps) < window:
            return ""
        recent = steps[-window:]
        if not all(step.get("action") == "browser_click" for step in recent):
            return ""

        refs: List[str] = []
        for step in recent:
            raw_input = step.get("input") or {}
            if isinstance(raw_input, dict):
                refs.append(str(raw_input.get("ref") or raw_input.get("target") or "").strip())
            else:
                refs.append("")

        repeated_ref = refs[0] if refs and refs[0] and all(ref == refs[0] for ref in refs) else ""
        return repeated_ref

    @staticmethod
    def _extract_creation_flow_oscillation(steps: List[Dict[str, Any]], window: int = 6) -> bool:
        """Detect bouncing between list and creation pages instead of progressing inside the builder."""
        if len(steps) < 4:
            return False

        recent = steps[-window:]
        click_steps = [step for step in recent if step.get("action") == "browser_click"]
        if len(click_steps) < 4:
            return False

        urls: List[str] = []
        for step in click_steps[-4:]:
            preview = str(step.get("result_preview") or "").lower()
            match = re.search(r"page url:\s*(\S+)", preview)
            if not match:
                return False
            urls.append(match.group(1))

        if len(urls) < 4:
            return False

        list_like = ["/forms\n" in url or url.rstrip().endswith("/forms") for url in urls]
        create_like = ["/forms/new" in url for url in urls]
        oscillates = (
            list_like[0] and create_like[1] and list_like[2] and create_like[3]
        ) or (
            create_like[0] and list_like[1] and create_like[2] and list_like[3]
        )
        return oscillates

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
        if not result_text:
            return False
        return (
            "### Snapshot" in result_text
            or "Page URL:" in result_text
            or result_text.startswith("URL:")
        )

    @staticmethod
    def _extract_visible_ref_labels(text: str) -> Dict[str, str]:
        """Extract a best-effort ref -> visible label map from MCP observations."""
        labels: Dict[str, str] = {}
        if not text:
            return labels

        for line in text.splitlines():
            line = line.strip()
            summary_match = re.match(r"-\s+(.+?)\s+ref=(e\d+)\b", line)
            if summary_match:
                label = summary_match.group(1).strip()
                ref = summary_match.group(2).strip()
                if label and ref and ref not in labels:
                    labels[ref] = label

        yaml_pattern = re.compile(
            r'(?:button|textbox|combobox|link|option)\s+"([^"]+)"[^\n]*?\[ref=(e\d+)\]',
            flags=re.IGNORECASE,
        )
        for match in yaml_pattern.finditer(text):
            label = match.group(1).strip()
            ref = match.group(2).strip()
            if label and ref and ref not in labels:
                labels[ref] = label

        return labels

    @staticmethod
    def _extract_required_form_field_labels(text: str) -> List[str]:
        """Extract visible required field labels from snapshot/summary text."""
        if not text:
            return []

        labels: List[str] = []
        patterns = [
            r'(?:textbox|combobox)\s+"([^"]*\*[^"]*)"',
            r'-\s+(?:textbox|combobox)\s+"([^"]*\*[^"]*)"\s+ref=',
        ]
        for pattern in patterns:
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                label = " ".join(str(match).split()).strip()
                if label and label not in labels:
                    labels.append(label)
        return labels

    @staticmethod
    def _extract_labeled_field_refs(text: str) -> Dict[str, str]:
        """Extract visible required/non-required textbox/combobox labels to refs."""
        refs: Dict[str, str] = {}
        if not text:
            return refs

        patterns = [
            re.compile(
                r'(?:textbox|combobox)\s+"([^"]+)"[^\n]*?\[ref=(e\d+)\]',
                flags=re.IGNORECASE,
            ),
            re.compile(
                r'-\s+(?:textbox|combobox)\s+"([^"]+)"\s+ref=(e\d+)\b',
                flags=re.IGNORECASE,
            ),
        ]
        for pattern in patterns:
            for match in pattern.finditer(text):
                label = " ".join(match.group(1).split()).strip()
                ref = match.group(2).strip()
                if label and ref and label not in refs:
                    refs[label] = ref
        return refs

    @staticmethod
    def _extract_named_items(text: str, item_type: str) -> List[str]:
        """Extract visible labels for a given UI item type from snapshot/summary text."""
        if not text:
            return []

        escaped = re.escape(item_type)
        items: List[str] = []
        patterns = [
            re.compile(rf'(?:^|\n)-\s+{escaped}\s+"([^"]+)"\s+ref=', flags=re.IGNORECASE),
            re.compile(rf'{escaped}\s+"([^"]+)"[^\n]*?\[ref=e\d+\]', flags=re.IGNORECASE),
        ]
        for pattern in patterns:
            for match in pattern.findall(text):
                label = " ".join(str(match).split()).strip()
                if label and label not in items:
                    items.append(label)
        return items

    @classmethod
    def _extract_visible_buttons(cls, text: str) -> List[str]:
        """Extract visible button labels from snapshot/summary text."""
        return cls._extract_named_items(text, "button")

    @classmethod
    def _extract_visible_links(cls, text: str) -> List[str]:
        """Extract visible link labels from snapshot/summary text."""
        return cls._extract_named_items(text, "link")

    @classmethod
    def _extract_visible_form_controls(cls, text: str) -> List[str]:
        """Extract visible textboxes and comboboxes from snapshot/summary text."""
        controls: List[str] = []
        for item_type in ("textbox", "combobox"):
            for label in cls._extract_named_items(text, item_type):
                entry = f"{item_type}: {label}"
                if entry not in controls:
                    controls.append(entry)
        return controls

    @classmethod
    def _extract_visible_options(cls, text: str) -> List[str]:
        """Extract currently visible dropdown/list option labels."""
        return cls._extract_named_items(text, "option")

    @staticmethod
    def _extract_page_url(text: str) -> str:
        """Extract the current page URL from observation text when present."""
        if not text:
            return ""
        match = re.search(r'(?:Page URL:|^URL:)\s*(\S+)', text, flags=re.IGNORECASE | re.MULTILINE)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _extract_page_title(text: str) -> str:
        """Extract the current page title from observation text when present."""
        if not text:
            return ""
        match = re.search(r'(?:Page Title:|^Title:)\s*(.+)$', text, flags=re.IGNORECASE | re.MULTILINE)
        return " ".join(match.group(1).split()).strip() if match else ""

    @classmethod
    def _build_structured_ui_state(cls, text: str) -> str:
        """Build a compact structured UI summary to help the LLM reason from facts."""
        if not text:
            return ""

        url = cls._extract_page_url(text)
        title = cls._extract_page_title(text)
        buttons = cls._extract_visible_buttons(text)
        links = cls._extract_visible_links(text)
        controls = cls._extract_visible_form_controls(text)
        options = cls._extract_visible_options(text)
        required_fields = cls._extract_required_form_field_labels(text)
        builder_markers = cls._builder_content_added_markers(text)

        lines = ["STRUCTURED UI STATE:"]
        if url:
            lines.append(f"- URL: {url}")
        if title:
            lines.append(f"- Title: {title}")
        if required_fields:
            lines.append(f"- Required fields: {', '.join(required_fields[:6])}")
        if controls:
            lines.append(f"- Visible form controls: {', '.join(controls[:8])}")
        if options:
            lines.append(f"- Open options: {', '.join(options[:8])}")
        if buttons:
            lines.append(f"- Visible buttons: {', '.join(buttons[:8])}")
        if links:
            lines.append(f"- Visible links: {', '.join(links[:8])}")
        if builder_markers:
            lines.append(f"- Builder item controls visible: {', '.join(builder_markers[:6])}")
        if any(cls._looks_like_builder_palette_label(button) for button in buttons):
            lines.append("- Builder palette present: yes")
        if re.search(r'\b(sign in|enter your password|forgot your password)\b', text, flags=re.IGNORECASE):
            lines.append("- Authentication surface visible: yes")

        return "\n".join(lines) if len(lines) > 1 else ""

    @staticmethod
    def _observation_is_option_only(text: str) -> bool:
        """Detect when the current observation is mostly an open option list, not the full form."""
        if not text:
            return False

        has_options = bool(PersonaAgent._extract_visible_options(text))
        has_controls = bool(PersonaAgent._extract_visible_form_controls(text))
        has_required = bool(PersonaAgent._extract_required_form_field_labels(text))
        return has_options and not has_controls and not has_required

    @staticmethod
    def _clean_scenario_literal(value: str) -> str:
        """Normalize a scenario-provided literal while preserving the intended visible value."""
        cleaned = " ".join(str(value or "").strip().split()).strip()
        if not cleaned:
            return ""
        cleaned = cleaned.strip("\"'")
        cleaned = re.sub(r"[. ]+$", "", cleaned).strip()
        return cleaned

    @staticmethod
    def _is_generic_scenario_choice(value: str) -> bool:
        """Ignore scenario placeholders that are not real visible labels or values."""
        normalized = " ".join(str(value or "").lower().split()).strip(" .")
        if not normalized:
            return True
        generic_phrases = (
            "one of the visible options",
            "a visible option",
            "the visible option",
            "one visible option",
            "visible option",
            "the required details",
            "required information",
            "form content",
            "a visible builder control",
        )
        return normalized in generic_phrases

    def _extract_scenario_expectations(self) -> Dict[str, str]:
        """Extract exact field values and component names from scenario key actions."""
        expectations: Dict[str, str] = {}
        key_actions = (self.scenario or {}).get("key_actions") or []
        if isinstance(key_actions, str):
            key_actions = [line.strip() for line in key_actions.splitlines() if line.strip()]

        patterns = [
            ("form_name", r"enter\s+(.+?)\s+in\s+the\s+form\s+name\s*\*\s+field"),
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
                    if key in {"form_type", "frequency", "mr_type", "builder_component", "submit_action"} and self._is_generic_scenario_choice(literal):
                        continue
                    expectations[key] = literal

        return expectations

    @staticmethod
    def _scenario_expected_text_for_label(label: str, expectations: Dict[str, str]) -> str:
        """Map visible field labels to exact scenario text values."""
        normalized = " ".join(str(label or "").lower().split())
        if "form name" in normalized:
            return expectations.get("form_name", "")
        if "description" in normalized:
            return expectations.get("description", "")
        return ""

    @staticmethod
    def _scenario_expected_option_for_label(label: str, expectations: Dict[str, str]) -> str:
        """Map visible combobox labels to exact scenario option values."""
        normalized = " ".join(str(label or "").lower().split())
        if "form type" in normalized:
            return expectations.get("form_type", "")
        if "frequency" in normalized:
            return expectations.get("frequency", "")
        if "m&r type" in normalized or "m r type" in normalized:
            return expectations.get("mr_type", "")
        return ""

    @staticmethod
    def _find_visible_ref_by_label(ref_labels: Dict[str, str], expected_label: str) -> str:
        """Find the best visible ref whose label matches the expected label text."""
        expected_norm = " ".join(str(expected_label or "").lower().split()).strip()
        if not expected_norm:
            return ""

        exact_match = ""
        partial_match = ""
        for ref, label in ref_labels.items():
            label_norm = " ".join(str(label or "").lower().split()).strip()
            if not label_norm:
                continue
            if label_norm == expected_norm:
                exact_match = ref
                break
            if expected_norm in label_norm or label_norm in expected_norm:
                partial_match = partial_match or ref
        return exact_match or partial_match

    @staticmethod
    def _looks_like_builder_palette_label(label: str) -> bool:
        """Detect builder palette cards/buttons that add components rather than accept text."""
        normalized = str(label or "").strip().lower()
        if not normalized:
            return False
        palette_markers = (
            "text input",
            "paragraph input",
            "number input",
            "date picker",
            "date input",
            "checkbox",
            "radio",
            "select",
            "dropdown",
            "form step",
            "form section",
            "single line text",
            "multi-line text",
            "numeric input",
            "collapsible section",
        )
        return any(marker in normalized for marker in palette_markers)

    @staticmethod
    def _builder_content_added_markers(text: str) -> List[str]:
        """Return visible markers that strongly suggest a builder field/section was added."""
        if not text:
            return []

        markers: List[str] = []
        for marker in ("Move up", "Move down", "Settings", "Delete"):
            if re.search(rf"\b{re.escape(marker)}\b", text, flags=re.IGNORECASE):
                markers.append(marker)
        return markers

    @staticmethod
    def _looks_like_publish_label(label: str) -> bool:
        """Detect finish/commit actions that should be gated when the builder is incomplete."""
        normalized = str(label or "").strip().lower()
        if not normalized:
            return False
        return any(token in normalized for token in ("publish", "save", "submit", "create"))

    @staticmethod
    def _normalize_visible_option_label(label: str) -> str:
        """Normalize option labels so fuzzy matching works for custom comboboxes."""
        normalized = re.sub(r"[^a-z0-9]+", " ", str(label or "").lower()).strip()
        return " ".join(normalized.split())

    @staticmethod
    def _extract_option_refs_from_text(text: str) -> set[str]:
        """Extract visible custom-dropdown option refs from observation text."""
        if not text:
            return set()
        option_refs = set(
            re.findall(r'-\s+option\s+"[^"]+"\s+ref=(e\d+)', text, flags=re.IGNORECASE)
        )
        option_refs.update(
            re.findall(
                r'option\s+"[^"]+"[^\n]*?\[ref=(e\d+)\]',
                text,
                flags=re.IGNORECASE,
            )
        )
        return {ref for ref in option_refs if ref}

    @staticmethod
    def _sanitize_react_output(text: str) -> str:
        """Drop non-ReAct garbage lines once structured output begins."""
        if not isinstance(text, str):
            return str(text)

        lines = text.splitlines()
        cleaned_lines: List[str] = []
        structured_started = False

        for line in lines:
            stripped = line.strip()
            upper = stripped.upper()

            # Normalize case variations: "Thought:" → "THOUGHT:", "Action:" → "ACTION:"
            if upper.startswith("THOUGHT:"):
                stripped = "THOUGHT:" + (stripped[8:] if len(stripped) > 8 else "")
            elif upper.startswith("ACTION:") and not upper.startswith("ACTION_INPUT:"):
                stripped = "ACTION:" + (stripped[7:] if len(stripped) > 7 else "")
            elif upper.startswith("ACTION_INPUT:"):
                stripped = "ACTION_INPUT:" + (stripped[13:] if len(stripped) > 13 else "")

            upper = stripped.upper()
            is_structured = (
                upper.startswith("THOUGHT:")
                or (upper.startswith("ACTION:") and not upper.startswith("ACTION_INPUT:"))
                or upper.startswith("ACTION_INPUT:")
                or stripped.upper() == "DONE"
            )

            if is_structured:
                cleaned_lines.append(stripped)
                structured_started = True
                continue

            # Ignore trailing garbage (e.g., random tokens) after structured block starts.
            if structured_started and stripped:
                continue

            if not structured_started and stripped:
                cleaned_lines.append(stripped)

        sanitized = "\n".join(cleaned_lines).strip()
        return sanitized if sanitized else text.strip()

    @staticmethod
    def _extract_first_action(
        ai_text: str,
        tool_names: List[str],
    ) -> tuple[Optional[str], Dict[str, Any]]:
        """Extract and normalize the first ACTION/ACTION_INPUT block."""
        action_name: Optional[str] = None
        action_input: Dict[str, Any] = {}

        # Handle empty or whitespace-only responses
        if not ai_text or not ai_text.strip():
            return None, {}

        for line in ai_text.split("\n"):
            stripped = line.strip()
            upper = stripped.upper()

            if upper.startswith("ACTION:") and not upper.startswith("ACTION_INPUT:"):
                if action_name is None:
                    raw_action = stripped.split(":", 1)[1].strip().strip("`\"' ")
                    if raw_action.startswith("{") and raw_action.endswith("}"):
                        try:
                            parsed_action = json.loads(raw_action)
                            if isinstance(parsed_action, dict):
                                nested_action = (
                                    parsed_action.get("tool")
                                    or parsed_action.get("action")
                                    or parsed_action.get("name")
                                )
                                nested_input = (
                                    parsed_action.get("action_input")
                                    or parsed_action.get("input")
                                    or parsed_action.get("args")
                                )
                                if isinstance(nested_action, str) and nested_action.strip():
                                    action_name = nested_action.strip()
                                if isinstance(nested_input, dict):
                                    action_input = nested_input
                                continue
                        except Exception:
                            pass
                    # Normalize punctuation noise such as "browser_click."
                    normalized = re.sub(r"[^a-zA-Z0-9_]+$", "", raw_action)
                    # Filter out common junk values from model outputs
                    if normalized and normalized.lower() not in ("none", "nnone", "", "nan", "null"):
                        action_name = normalized
            elif upper.startswith("ACTION_INPUT:"):
                if action_name and not action_input:
                    raw_input = stripped.split(":", 1)[1].strip()
                    json_match = re.search(r"\{.*\}", raw_input)
                    if json_match:
                        raw_input = json_match.group(0)
                    try:
                        parsed = json.loads(raw_input)
                        if isinstance(parsed, dict):
                            action_input = parsed
                        elif isinstance(parsed, str):
                            action_input = {"url": parsed}
                    except Exception:
                        if raw_input.startswith(('"', "'")):
                            action_input = {"url": raw_input.strip('"\' ')}

        if not action_name:
            for tool_name in tool_names:
                if re.search(rf"\b{re.escape(tool_name)}\b", ai_text or "", re.IGNORECASE):
                    action_name = tool_name
                    break

        if action_name:
            lowered = action_name.lower()
            for tool_name in tool_names:
                if tool_name.lower() == lowered:
                    action_name = tool_name
                    break

        # Auto-correct browser_select_option schema mismatches from model output.
        if action_name == "browser_select_option" and "value" in action_input:
            action_input["values"] = [action_input.pop("value")]
        if action_name == "browser_select_option" and "target" not in action_input:
            if "ref" in action_input:
                action_input["target"] = action_input["ref"]
            elif "selector" in action_input:
                action_input["target"] = action_input["selector"]

        return action_name, action_input
    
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
                response = self.llm.invoke(messages)
                response_text = response.content
                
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
        sc = self.scenario or {}
        scenario_block = ""
        if sc:
            scenario_block = (
                f"\nScenario : {sc.get('name', '')}\n"
                f"Goal     : {sc.get('objectif', sc.get('description', ''))}\n"
                f"Success  : {sc.get('critere_succes', '')}\n"
            )

        return (
            f"You are acting as: {self.user.get('id', 'persona')}\n"
            f"Objective: {self.user.get('objectif', '')}\n"
            f"{scenario_block}\n"
            f"Starting URL: {start_url}\n\n"
            "Use the available browser tools to complete the task. Navigate to the URL, "
            "interact with the page elements, and fulfil the scenario goal. "
            "When done, summarise what you did and the final outcome."
        )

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
        
        # DEBUG: Print credentials from system prompt
        if "LOGIN CREDENTIALS" in self.system_prompt:
            print("✅ LOGIN CREDENTIALS SECTION FOUND IN SYSTEM PROMPT")
            # Extract and print the credentials section
            cred_start = self.system_prompt.find("LOGIN CREDENTIALS")
            cred_end = self.system_prompt.find("##", cred_start + 100)
            if cred_start > 0:
                print(self.system_prompt[cred_start:min(cred_end, cred_start + 500)])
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
            strategy = strategy_obj.build_strategy(start_url)
            site_rules = strategy_obj.get_site_rules()

            # Get credentials from strategy (handles site-specific fallback)
            credentials = self._resolve_forced_credentials(strategy_obj.get_credentials())

            # Extract persona traits for compression and guards
            vitesse = self.user.get("vitesse_navigation", "rapide")
            sensibilite = self.user.get("sensibilite_prix", "faible")
            tolerance = self.user.get("tolerance_erreurs", "haute")
            patience_sec = self.user.get("patience_attente_sec", 5)
            device = self.user.get("device", "desktop")
            persona_id = self.user.get("id", "unknown")
            runtime_profile = self._persona_runtime_profile(self.user)

            # Define max_prod for snapshot compression
            max_prod = 3 if vitesse == "rapide" else None
            # Give content-heavy sites a larger observation budget.
            max_snapshot_chars = 16000 if strategy_obj.DEFAULT_MAX_STEPS >= 40 else 12000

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

            system_msg = SystemMessage(content=(
                f"You are a web automation agent.\n\n"
                f"{scenario_desc_text}"
                f"OBJECTIVE: {objectif}\n"
                f"PERSONA: {persona_id} | device={device}\n"
                f"START URL: {start_url}\n\n"
                f"PERSONA EXECUTION STYLE: {runtime_profile['behavior_summary']}\n"
                f"WAITING PREFERENCE: this persona is comfortable waiting about {runtime_profile['preferred_wait_seconds']} seconds for a visible state change before changing strategy.\n\n"
                f"{key_actions_text}"
                f"{success_criteria_text}"
                f"{credentials_guidance}"
                f"TOOLS:\n{tools_text}\n\n"
                "RULES:\n"
                "1. Read OBSERVATIONS carefully after each browser_snapshot or action result.\n"
                "1b. When a STRUCTURED UI STATE block is present, use it first to understand the current page, required fields, open options, and actionable controls before choosing the next tool.\n"
                "2. Use ref=eXXX from OBSERVATIONS when clicking elements.\n"
                "3. browser_type requires 'text' as STRING and a target ref: {\"ref\": \"eXX\", \"target\": \"eXX\", \"text\": \"Hello\"}\n"
                "4. browser_select_option requires 'values' as ARRAY and a target ref: {\"ref\": \"eXX\", \"target\": \"eXX\", \"values\": [\"Option\"]}\n"
                "4b. If a field is a custom combobox/button instead of a native <select>, do NOT use browser_select_option. Click the trigger once, inspect the visible option refs, then click the matching option ref.\n"
                "4c. When a scenario step says to choose a visible option but does not name a specific option, NEVER invent option text. Only use option labels that are actually present in the latest OBSERVATION or VISIBLE OPTIONS list.\n"
                "4d. If the option you first guessed is not visible, immediately switch to one of the visible option labels instead of inventing a near match.\n"
                "4e. Treat buttons, cards, and palette controls as activators unless OBSERVATIONS identify them as editable form controls such as textbox or combobox.\n"
                "5. Never use 'values' for browser_type. Use only 'text'.\n"
                "6. ACTION_INPUT must be valid JSON format.\n"
                "7. Output ONLY ONE action per response.\n"
                "8. For scrolling use: browser_evaluate {\"function\": \"() => window.scrollBy(0, 3000)\"}\n"
                "9. browser_evaluate ONLY accepts {\"function\": \"...\"} - no other parameters.\n"
                "10. If you are redirected to a login/auth page, do not guess selectors or credentials.\n"
                "11. On any login/auth page, use browser_snapshot before browser_type so you can inspect the current fields.\n"
                "12. If navigation keeps returning to the same login page, stop re-navigating and inspect the current page.\n\n"
                f"## SITE-SPECIFIC RULES:\n{site_rules}\n\n"
                f"## NAVIGATION STRATEGY (FOLLOW THESE STEPS):\n{strategy}\n\n"
                "## RESPONSE FORMAT (CRITICAL - use this EXACTLY):\n"
                "THOUGHT: <your reasoning>\n"
                "ACTION: <tool_name>\n"
                "ACTION_INPUT: {...}\n\n"
                "When finished: THOUGHT: <summary>\nDONE"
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
            publish_attempt_count = 0
            form_type_completed_seen = False
            pending_child_field_check_label: Optional[str] = None
            pending_child_field_check_attempts = 0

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
                            and "/forms/new" in recent_previews
                            and any(token in recent_previews for token in ["publish form", "save", "submit"])
                        ):
                            nudge = (
                                "WARNING: You are repeating the same finish action on the creation page with no visible success. "
                                "Do NOT click the publish/save button again immediately. "
                                "Take browser_snapshot and inspect the visible required inputs first, especially fields like form name, form type, description, "
                                "or missing builder content. If a required field or option is still empty, fill/select it before trying the finish action again. "
                                "If no confirmation appears after one more well-prepared attempt, navigate back to the list and verify whether the record was created."
                            )
                            print("Submit-loop guard injected")
                            messages.append(HumanMessage(content=nudge))

                if self._extract_creation_flow_oscillation(steps_detail, window=6):
                    nudge = (
                        "WARNING: You are oscillating between the forms list and the form creation page with no progress. "
                        "If you already reached /forms/new, stay there and work with the visible builder controls. "
                        "Do NOT click 'Form Builder', 'Back to forms', or the create action again unless the current page clearly blocks progress. "
                        "Take browser_snapshot on the current creation page and continue from the visible fields, form type, or component options."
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
                            auth_nudge += f" Use the provided username exactly: {username}."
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
                        response = _current_llm.invoke(messages)
                        ai_text = response.content if hasattr(response, "content") else str(response)
                        ai_text = self._sanitize_react_output(ai_text)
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

                print(f"📥 LLM response:\n{ai_text}\n")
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
                        current_url_hint = (latest_page_observation_text or "").lower()
                        on_forms_list = "/forms" in current_url_hint and "/forms/new" not in current_url_hint
                        if (
                            create_flow_expected
                            and on_forms_list
                            and "create form" in thought_lower
                            and "create form" not in self._normalize_visible_option_label(current_label_raw)
                        ):
                            matching_ref = self._find_visible_ref_by_label(ref_labels, "Create Form")
                            if matching_ref:
                                print(
                                    "🧭 Create-flow click guard: redirecting click from "
                                    f"'{current_label_raw or current_ref}' to visible 'Create Form'"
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

                if not _skip_tool_execution and latest_page_observation_text:
                    if self._builder_content_added_markers(latest_page_observation_text):
                        builder_content_added_seen = True
                    labeled_field_refs = self._extract_labeled_field_refs(latest_page_observation_text)
                    if "Application Type *" in labeled_field_refs:
                        pending_required_field_label = "Application Type *"
                        pending_required_field_ref = labeled_field_refs["Application Type *"]
                        pending_child_field_check_label = None
                        pending_child_field_check_attempts = 0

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
                    and pending_child_field_check_label == "Application Type *"
                    and action_name in ("browser_click", "browser_type", "browser_select_option", "browser_navigate", "browser_navigate_back")
                ):
                    try:
                        snap_result = await session.call_tool("browser_snapshot", {})
                        snap_str = str(snap_result)
                        latest_page_observation_text = snap_str
                        _precomputed_result_str = snap_str
                        revealed_refs = self._extract_labeled_field_refs(snap_str)
                        if "Application Type *" in revealed_refs:
                            pending_required_field_label = "Application Type *"
                            pending_required_field_ref = revealed_refs["Application Type *"]
                            pending_child_field_check_label = None
                            pending_child_field_check_attempts = 0
                            note = (
                                "\n\nPOST-FORM-TYPE RECHECK: 'Application Type *' is now visible after selecting 'Application'. "
                                f"Use its combobox ref {pending_required_field_ref} next and choose one visible option before adding fields or publishing."
                            )
                        else:
                            pending_child_field_check_attempts += 1
                            if pending_child_field_check_attempts >= 2:
                                pending_child_field_check_label = None
                                pending_child_field_check_attempts = 0
                                note = (
                                    "\n\nPOST-FORM-TYPE RECHECK: No newly revealed 'Application Type *' field was detected after dedicated recheck snapshots. "
                                    "Proceed using the current visible required fields only."
                                )
                            else:
                                note = (
                                    "\n\nPOST-FORM-TYPE RECHECK: You selected 'Application'. "
                                    "Before any other action, inspect the updated form carefully for a newly revealed required child field such as 'Application Type *'."
                                )
                        _precomputed_result_for_llm = compressor.compress(
                            snap_str,
                            site_type=site_type,
                            max_chars=max_snapshot_chars,
                            max_products=max_prod,
                        ) + note
                        _skip_tool_execution = True
                    except Exception as e:
                        print(f"⚠ Post-form-type recheck snapshot failed: {e}")

                if (
                    not _skip_tool_execution
                    and latest_page_observation_text
                    and "/forms/new" in latest_page_observation_text.lower()
                    and "form type *" not in completed_core_field_labels
                    and action_name in ("browser_click", "browser_type", "browser_select_option", "browser_navigate", "browser_navigate_back")
                ):
                    visible_field_refs = self._extract_labeled_field_refs(latest_page_observation_text)
                    form_type_ref = visible_field_refs.get("Form Type *", "")
                    thought_lower = (ai_text or "").lower()
                    current_label_guess = ""
                    if current_ref:
                        current_label_guess = self._extract_visible_ref_labels(latest_page_observation_text).get(current_ref, "")
                    is_handling_form_type = bool(
                        (form_type_ref and current_ref == form_type_ref)
                        or "form type" in thought_lower
                        or current_label_guess.lower().startswith("form type")
                    )
                    is_safe_refresh = action_name == "browser_snapshot"
                    if not is_handling_form_type and not is_safe_refresh:
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            latest_page_observation_text = snap_str
                            _precomputed_result_str = snap_str
                            refreshed_refs = self._extract_labeled_field_refs(snap_str)
                            refreshed_form_type_ref = refreshed_refs.get("Form Type *", form_type_ref)
                            _precomputed_result_for_llm = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            ) + (
                                "\n\nREQUIRED FIELD GATE: 'Form Type *' must be selected before adding builder components, publishing, or leaving the page. "
                                f"Use the Form Type combobox ref {refreshed_form_type_ref or form_type_ref} next, open it, and click one visible option."
                            )
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"âš  Form Type required-field gate snapshot failed: {e}")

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
                    if (
                        not open_combobox_option_refs
                        and current_label
                        and any(token in current_label.lower() for token in ("form type", "application type", "project type", "frequency", "m&r type"))
                        and (not expected_visible_option or requested_builder_like_value)
                    ):
                        print(
                            (
                                "🔁 Builder-label combobox guard: opening "
                                if requested_builder_like_value
                                else "🔁 Generic combobox guard: opening "
                            )
                            + f"'{current_label}' before choosing from visible options"
                        )
                        action_name = "browser_click"
                        action_input = {"ref": current_ref, "target": current_ref}
                        current_label_raw = current_label
                        current_ref = str(current_ref)
                    if (
                        form_type_completed_seen
                        and "form type" in current_label.lower()
                        and pending_required_field_label != "Application Type *"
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
                                "\n\nFORM TYPE GUARD: Form Type was already selected earlier. "
                                "Do not reopen or reselect it unless a newly visible required child field depends on it. "
                                "Use fresh refs to complete any remaining required fields, add builder content, or publish."
                            )
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"⚠ Form type guard snapshot failed: {e}")

                if (
                    not _skip_tool_execution
                    and pending_required_field_label == "Application Type *"
                    and pending_required_field_ref
                    and action_name in ("browser_click", "browser_type", "browser_select_option", "browser_navigate", "browser_navigate_back")
                ):
                    thought_lower = (ai_text or "").lower()
                    current_ref_lower = current_ref.lower()
                    is_handling_pending_field = (
                        current_ref == pending_required_field_ref
                        or "application type" in thought_lower
                        or "projecttype" in current_ref_lower
                    )
                    is_safe_refresh = action_name == "browser_snapshot"
                    if not is_handling_pending_field and not is_safe_refresh:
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
                                "\n\nREQUIRED FIELD GATE: 'Application Type *' is visible and must be completed before "
                                "adding fields, publishing, navigating away, or reopening Form Type. "
                                f"Use the Application Type combobox ref {pending_required_field_ref} next, then choose one visible option."
                            )
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"⚠ Required-field gate snapshot failed: {e}")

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
                        builder_content_added_seen
                        and "form type" in current_label
                        and form_type_completed_seen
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
                                "\n\nFORM STATE GUARD: Form Type was already completed earlier and builder content is already present. "
                                "Do NOT reopen Form Type unless a newly visible dependent required field explicitly needs attention. "
                                "Continue with newly revealed required fields, builder state, or a single publish attempt."
                            )
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"⚠ Form state guard snapshot failed: {e}")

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
                        and pending_child_field_check_label == "Application Type *"
                    ):
                        try:
                            snap_result = await session.call_tool("browser_snapshot", {})
                            snap_str = str(snap_result)
                            latest_page_observation_text = snap_str
                            _precomputed_result_str = snap_str
                            revealed_refs = self._extract_labeled_field_refs(snap_str)
                            if "Application Type *" in revealed_refs:
                                pending_required_field_label = "Application Type *"
                                pending_required_field_ref = revealed_refs["Application Type *"]
                                pending_child_field_check_label = None
                                pending_child_field_check_attempts = 0
                                note = (
                                    "\n\nDEPENDENT FIELD GATE: 'Application Type *' appeared after selecting Form Type. "
                                    f"Use its combobox ref {pending_required_field_ref} next and choose one visible option before publishing."
                                )
                            else:
                                note = (
                                    "\n\nDEPENDENT FIELD GATE: You selected 'Application', but the dependent-field recheck is not complete yet. "
                                    "Inspect the updated form carefully before publishing. Do not assume the form is ready until this check is resolved."
                                )
                            _precomputed_result_for_llm = compressor.compress(
                                snap_str,
                                site_type=site_type,
                                max_chars=max_snapshot_chars,
                                max_products=max_prod,
                            ) + note
                            _skip_tool_execution = True
                        except Exception as e:
                            print(f"⚠ Dependent field publish gate snapshot failed: {e}")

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
                    if target_ref and latest_page_observation_text:
                        ref_labels = self._extract_visible_ref_labels(latest_page_observation_text)
                        target_label = ref_labels.get(target_ref, "")
                        target_label_lower = target_label.lower()
                        if (
                            not _skip_tool_execution
                            and target_label_lower in completed_core_field_labels
                            and target_label_lower in {"form name *", "description"}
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

                print(f"🎬 Executing: {action_name}({action_input})")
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
                            if "/forms/new" in result_str.lower():
                                required_labels = self._extract_required_form_field_labels(result_str)
                                extra_required = [
                                    label for label in required_labels
                                    if "form name" not in label.lower() and "description" not in label.lower()
                                ]
                                if extra_required:
                                    result_for_llm += (
                                        "\n\nFORM BUILDER REQUIRED FIELDS: "
                                        + ", ".join(extra_required[:4])
                                        + ". Fill or select every visible required field marked with * before trying to publish. "
                                          "If choosing one field reveals another required dropdown such as Application Type, M&R Type, or Frequency, complete that new required field too."
                                    )
                                elif required_labels:
                                    result_for_llm += (
                                        "\n\nFORM BUILDER NOTE: Complete every visible required field marked with * before trying to publish. "
                                        "If selecting Form Type reveals another required dropdown, complete that new required field before adding fields or publishing."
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
                            normalized_label = current_label_raw.strip().lower()
                            if normalized_label in {"form name *", "description"}:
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
                                snapshots_to_try = 2 if (
                                    "form type" in selected_trigger_label.lower()
                                    and selected_option_label.strip().lower() == "application"
                                ) else 1
                                for snapshot_idx in range(snapshots_to_try):
                                    if snapshot_idx > 0:
                                        await asyncio.sleep(0.6)
                                    snap_after_option = await session.call_tool("browser_snapshot", {})
                                    candidate_text = str(snap_after_option)
                                    snap_text = candidate_text
                                    if "Application Type *" in self._extract_labeled_field_refs(candidate_text):
                                        break

                                clicked_combobox_option = True
                                recent_combobox_trigger_ref = open_combobox_trigger_ref
                                open_combobox_trigger_ref = None
                                open_combobox_repeat_count = 0
                                open_combobox_option_refs = set()
                                result_str = snap_text
                                latest_page_observation_text = snap_text
                                result_for_llm = compressor.compress(
                                    snap_text,
                                    site_type=site_type,
                                    max_chars=max_snapshot_chars,
                                    max_products=max_prod,
                                ) + (
                                    "\n\nCOMBOBOX OPTION SELECTED: A dropdown option was chosen. "
                                    "Use fresh visible refs from this updated page state for the next action. "
                                    "Do NOT reuse the previous combobox trigger ref unless you intentionally need to reopen that field. "
                                    "If a new required field appeared after this selection, complete that new field next."
                                )
                                structured_ui_state = self._build_structured_ui_state(snap_text)
                                if structured_ui_state:
                                    result_for_llm += "\n\n" + structured_ui_state
                                if selected_pending_required:
                                    pending_required_field_label = None
                                    pending_required_field_ref = None
                                if "form type" in selected_trigger_label.lower():
                                    form_type_completed_seen = True
                                    completed_core_field_labels.add("form type *")
                                    publish_attempt_count = 0
                                    revealed_fields = self._extract_labeled_field_refs(snap_text)
                                    if "Application Type *" in revealed_fields:
                                        pending_required_field_label = "Application Type *"
                                        pending_required_field_ref = revealed_fields["Application Type *"]
                                        pending_child_field_check_label = None
                                        pending_child_field_check_attempts = 0
                                        result_for_llm += (
                                            "\n\nNEW REQUIRED FIELD DETECTED: 'Application Type *' appeared after choosing Form Type. "
                                            f"Use its combobox ref {pending_required_field_ref} next and choose one visible option before adding fields or publishing."
                                        )
                                    elif selected_option_label.strip().lower() == "application":
                                        pending_child_field_check_label = "Application Type *"
                                        pending_child_field_check_attempts = 0
                                        result_for_llm += (
                                            "\n\nPOST-FORM-TYPE CHECK: You selected 'Application'. "
                                            "Before adding fields or publishing, inspect the updated form carefully for any newly revealed required child field such as 'Application Type *'. "
                                            "Do not continue until this recheck is complete."
                                        )
                            except Exception as e:
                                print(f"⚠ Post-option snapshot failed: {e}")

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
                                auth_note += f" Use the provided username exactly: {username}."
                            if password:
                                auth_note += " Use the provided password exactly as supplied in the credentials section."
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
                                print(f"   Session active for: {credentials.get("username", "")}")
                            # Check if this is a login page
                            elif ("login" in result_str.lower() and
                                  ("username" in result_str.lower() or "password" in result_str.lower() or
                                   "email" in result_str.lower() or "sign in" in result_str.lower())):
                                print("🔐 Login form detected! Auto-filling credentials...")
                                print(f"   Username: {credentials.get("username", "")}")
                                print(f"   Password: {credentials.get("password", "")}")

                                try:
                                    # Use browser_evaluate with JavaScript to fill form fields directly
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
                                            usernameInput.value = '{credentials.get("username", "")}';
                                            usernameInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
                                            usernameInput.dispatchEvent(new Event('change', {{ bubbles: true }}));
                                            filled++;
                                        }}

                                        // Find and fill password field
                                        let passwordInput = document.querySelector('input[type="password"]') ||
                                                           document.querySelector('input[name*="pass"]');
                                        if (passwordInput) {{
                                            passwordInput.focus();
                                            passwordInput.value = '{credentials.get("password", "")}';
                                            passwordInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
                                            passwordInput.dispatchEvent(new Event('change', {{ bubbles: true }}));
                                            filled++;
                                        }}

                                        return {{ filled: filled, username: usernameInput?.value || 'not found', password: passwordInput?.value ? '***' : 'not found' }};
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
                                    result_for_llm += f"\n\n✓ CREDENTIALS AUTO-FILLED:\n   Username: {credentials.get("username", "")}\n   Password: ***\n\nNow click 'Log me in' button to complete login."
                                    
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

                    print(f"📤 Tool result ({len(result_str)} chars → {len(result_for_llm)} compressed):")
                    print(result_for_llm[:500] + "...\n")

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
                        objective_reached = self._update_objective_verification(
                            verification_state,
                            result_str=result_str,
                            result_for_llm=result_for_llm,
                            action_name=action_name,
                            action_input=action_input,
                        ) or objective_reached

                    create_detail_success = bool(
                        verification_state.get("profile_kind") == "create"
                        and current_url_for_success
                        and _re.search(r"/forms/form/[0-9a-f-]+", current_url_for_success, flags=_re.IGNORECASE)
                        and (
                            (action_name == "browser_click" and "save form" in observed)
                            or "save form" in observed
                            or "saved" in observed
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

                # BROWSER USE INTEGRATION — START
                # Take screenshot on key steps to give LLM visual context
                # Only on steps that change page content meaningfully
                visual_steps = (
                    "browser_navigate",
                    "browser_snapshot",
                    "browser_click",
                    "browser_type",
                )
                if _use_observation_images and action_name in visual_steps:
                    try:
                        # Try Browser Use first (preferred for screenshots)
                        if bu_browser is not None:
                            try:
                                self._last_screenshot = await self._capture_sandbox_screenshot(bu_browser)
                                if self._last_screenshot:
                                    print(f"👁️  Vision: screenshot captured (Browser Use)")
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
                observation_text = (
                    f"OBSERVATION ({action_name}):\n"
                    f"{result_for_llm}\n\n"
                    + (self._strict_done_status_text(verification_state) if strict_done else "")
                    + "Next?"
                )
                # VISION MODE — START
                vision_image_attached = False
                if self._last_screenshot and _use_observation_images:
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
                    "thought": ai_text,
                    "action": action_name,
                    "input": action_input,
                    "vision_image_attached": vision_image_attached,
                    "result_preview": result_str[:1000],
                })

                if objective_reached and (strict_done or verification_state.get("profile_kind") == "create"):
                    print("✅ Objective reached from observations — stopping run")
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
            return {
                "status": "max_steps_reached",
                "response": "Max steps reached",
                "steps": max_steps,
                "steps_detail": steps_detail,
            }
