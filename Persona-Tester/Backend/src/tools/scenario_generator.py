"""
Scenario Generator - LLM-powered scenario generation for ReAct agent

Instead of generating executable Playwright scripts, this module generates
structured scenario JSON that guides the ReAct agent's navigation behavior.

The scenario includes high-level WHAT-to-do steps (not HOW), allowing the
agent to use its own reasoning and tools to accomplish each step.
"""

import os
import json
import re
from typing import Dict, Any, List, Optional
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI


class ScenarioGenerator:
    """
    LLM-powered scenario generator that:
    1. Takes persona + website analysis
    2. Generates a structured scenario with high-level steps
    3. Returns scenario JSON for ReAct agent guidance
    """

    MAX_SCENARIO_STEPS = 15
    MAX_SUCCESS_CRITERIA = 6

    def __init__(
        self,
        provider: str = "ollama",
        model: str = None,
        temperature: float = 0.4
    ):
        """
        Initialize the Scenario Generator with an LLM.

        Args:
            provider: LLM provider ('ollama', 'openai', 'github', 'google', 'groq')
            model: Model name (defaults based on provider)
            temperature: LLM temperature for creativity (0.3-0.7 recommended)
        """
        self.provider = provider
        self.temperature = temperature
        self.llm = self._init_llm(provider, model)

    def _init_llm(self, provider: str, model: str = None) -> ChatOpenAI:
        """Initialize LLM based on provider."""
        if provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            return ChatOpenAI(
                model=model or os.getenv("OLLAMA_MODEL", "qwen2"),
                base_url=base_url,
                api_key="ollama",
                temperature=self.temperature,
                max_tokens=2500,
            )
        if provider == "google":
            google_key = os.getenv("GOOGLE_API_KEY")
            if not google_key:
                raise ValueError("GOOGLE_API_KEY not set in .env")
            return ChatGoogleGenerativeAI(
                model=model or "gemini-1.5-flash",
                google_api_key=google_key,
                temperature=self.temperature,
                max_output_tokens=2500,
            )
        elif provider == "github":
            api_key = os.getenv("GITHUB_TOKEN")
            if not api_key:
                raise ValueError("GITHUB_TOKEN not set in .env")
            return ChatOpenAI(
                model=model or "gpt-4.1-mini",
                base_url="https://models.github.ai/inference",
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=2500,
            )
        elif provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not set in .env")
            return ChatOpenAI(
                model=model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=2500,
            )
        else:  # openai (default)
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set in .env")
            base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or "https://api.openai.com/v1"
            return ChatOpenAI(
                model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                base_url=base_url,
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=2500,
            )

    def _build_llm_context(self, website_analysis: Dict[str, Any], max_chars: int = 2000) -> str:
        """
        Extract and truncate the LLM context from website analysis.
        Prefers llm_context markdown; falls back to structured fields.
        """
        if not website_analysis:
            return "No website analysis available."

        # Try llm_context first (compact markdown from WebsiteAnalyzer)
        llm_ctx = website_analysis.get("llm_context")
        if isinstance(llm_ctx, str) and llm_ctx.strip():
            return llm_ctx.strip()[:max_chars]

        # Fallback: build from structured fields
        parts = []

        site_type = website_analysis.get("site_type") or website_analysis.get("type", "website")
        parts.append(f"Site type: {site_type}")

        purpose = website_analysis.get("primary_purpose")
        if purpose:
            parts.append(f"Purpose: {purpose}")

        features = website_analysis.get("key_features", [])
        if features:
            parts.append(f"Key features: {', '.join(str(f) for f in features[:8])}")

        user_actions = website_analysis.get("user_actions", [])
        if user_actions:
            parts.append(f"User actions: {', '.join(str(a) for a in user_actions[:6])}")

        forms = website_analysis.get("forms_and_inputs", [])
        if forms:
            parts.append(f"Forms/inputs: {', '.join(str(f) for f in forms[:5])}")

        return "\n".join(parts)[:max_chars]

    @staticmethod
    def _observed_ui_evidence(website_analysis: Dict[str, Any]) -> str:
        """Collect broad UI evidence, including task-flow captures, for sanitization."""
        parts: List[str] = []

        for key in ("llm_context", "primary_purpose", "description", "navigation_patterns"):
            value = website_analysis.get(key)
            if value:
                parts.append(str(value))

        for key in ("key_features", "user_actions", "forms_and_inputs", "user_pain_points"):
            values = website_analysis.get(key) or []
            if isinstance(values, list):
                parts.extend(str(v) for v in values if str(v).strip())

        pages = ScenarioGenerator._task_flow_pages(website_analysis)
        if isinstance(pages, list):
            for page in pages[:12]:
                if isinstance(page, dict):
                    for key in ("title", "url", "markdown"):
                        value = page.get(key)
                        if value:
                            parts.append(str(value))
                    task_fields = page.get("task_fields") or []
                    if isinstance(task_fields, list):
                        parts.extend(str(v) for v in task_fields if str(v).strip())

        return " ".join(parts).lower()

    @staticmethod
    def _task_flow_pages(website_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        pages = website_analysis.get("pages_crawled") or []
        if not isinstance(pages, list):
            return []
        task_pages = [
            page for page in pages
            if isinstance(page, dict) and "#task" in str(page.get("url") or "").lower()
        ]
        return task_pages or [page for page in pages if isinstance(page, dict)]

    @staticmethod
    def _is_plausible_field_label(label: str) -> bool:
        normalized = " ".join(str(label or "").split()).strip()
        lowered = normalized.lower()
        if not normalized:
            return False
        if lowered in {"of *", "type *", "name *"}:
            return False
        if "*" in normalized and len(normalized) < 6:
            return False
        if "*" in normalized and " " not in normalized and len(normalized) < 10:
            return False
        if normalized.endswith(":"):
            return False
        return True

    def _build_persona_context(self, persona: Dict[str, Any]) -> str:
        """Build persona context section for the prompt."""
        lines = []

        nom = persona.get("nom", "Unknown")
        lines.append(f"Name: {nom}")

        objectif = persona.get("objectif", "Complete the task")
        lines.append(f"Objective: {objectif}")

        vitesse = persona.get("vitesse_navigation", "moyenne")
        lines.append(f"Navigation speed: {vitesse}")

        style = persona.get("style_navigation", "normal")
        lines.append(f"Navigation style: {style}")

        device = persona.get("device", "desktop")
        lines.append(f"Device: {device}")

        patience = persona.get("patience_attente_sec", 15)
        lines.append(f"Patience (seconds): {patience}")

        sensibilite_prix = persona.get("sensibilite_prix", "faible")
        lines.append(f"Price sensitivity: {sensibilite_prix}")

        tolerance = persona.get("tolerance_erreurs", "haute")
        lines.append(f"Error tolerance: {tolerance}")

        return "\n".join(lines)

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        """Extract lightweight content tokens for objective/site alignment checks."""
        tokens = re.findall(r"[a-z0-9]+", str(text or "").lower())
        stopwords = {
            "the", "and", "for", "with", "from", "that", "this", "into", "over",
            "your", "their", "then", "when", "using", "visible", "relevant",
            "site", "website", "page", "workflow", "state", "area", "path",
            "une", "des", "les", "pour", "avec", "dans", "sur", "ces",
            "the", "a", "an", "to", "of", "in", "on",
        }
        return {token for token in tokens if len(token) > 2 and token not in stopwords}

    def _objective_site_brief(self, website_analysis: Dict[str, Any], objective: str) -> str:
        """Summarize only observed evidence that is relevant to the objective."""
        objective_tokens = self._content_tokens(objective)
        evidence_chunks: List[str] = []

        for key in ("primary_purpose", "description", "llm_context", "navigation_patterns"):
            value = website_analysis.get(key)
            if value:
                evidence_chunks.append(str(value))

        for key in ("key_features", "user_actions", "forms_and_inputs", "user_pain_points"):
            values = website_analysis.get(key) or []
            if isinstance(values, list):
                evidence_chunks.extend(str(v) for v in values if str(v).strip())

        relevant: List[str] = []
        seen = set()
        for chunk in evidence_chunks:
            normalized = " ".join(str(chunk).split())
            if not normalized:
                continue
            chunk_tokens = self._content_tokens(normalized)
            if objective_tokens and not (objective_tokens & chunk_tokens):
                continue
            if normalized not in seen:
                seen.add(normalized)
                relevant.append(normalized)
            if len(relevant) >= 8:
                break

        if not relevant:
            fallback = []
            for key in ("key_features", "user_actions", "forms_and_inputs"):
                values = website_analysis.get(key) or []
                if isinstance(values, list):
                    fallback.extend(" ".join(str(v).split()) for v in values if str(v).strip())
            relevant = [item for item in fallback if item][:6]

        if not relevant:
            return "- No structured workflow evidence was extracted; stay generic and use only visible UI cues."

        return "\n".join(f"- {item}" for item in relevant[:8])

    def _observed_controls_catalog(self, website_analysis: Dict[str, Any], max_lines: int = 24) -> str:
        """Extract concrete buttons, links, and form controls from crawled page evidence."""
        lines: List[str] = []
        seen = set()

        def add_line(prefix: str, label: str) -> None:
            normalized = " ".join(str(label).split())
            if not normalized:
                return
            line = f"- {prefix}: {normalized}"
            key = line.lower()
            if key not in seen:
                seen.add(key)
                lines.append(line)

        def extract_from_text(text: str) -> None:
            if not text:
                return
            for match in re.findall(r'button\s+"([^"]+)"', text, flags=re.IGNORECASE):
                add_line("button", match)
            for match in re.findall(r'link\s+"([^"]+)"', text, flags=re.IGNORECASE):
                add_line("link", match)
            for match in re.findall(r'(?:textbox|combobox|checkbox|radio)\s+"([^"]+)"', text, flags=re.IGNORECASE):
                add_line("field", match)

            blocks = {
                "BUTTONS:": "button",
                "LINKS:": "link",
                "FORM CONTROLS:": "field",
            }
            for header, kind in blocks.items():
                idx = text.find(header)
                if idx == -1:
                    continue
                block = text[idx:].split("\n\n", 1)[0]
                for raw_line in block.splitlines()[1:]:
                    raw_line = raw_line.strip()
                    if raw_line.startswith("- "):
                        add_line(kind, raw_line[2:])

        structured_controls = website_analysis.get("observed_controls") or []
        if isinstance(structured_controls, list):
            for control in structured_controls:
                if isinstance(control, dict):
                    add_line(str(control.get("kind") or "control"), str(control.get("label") or ""))

        llm_ctx = str(website_analysis.get("llm_context") or "")
        extract_from_text(llm_ctx)

        pages = self._task_flow_pages(website_analysis)
        if isinstance(pages, list):
            for page in pages[:12]:
                if not isinstance(page, dict):
                    continue
                for key in ("markdown", "title", "url"):
                    extract_from_text(str(page.get(key) or ""))
                task_fields = page.get("task_fields") or []
                if isinstance(task_fields, list):
                    for field in task_fields:
                        extract_from_text(str(field))

        if not lines:
            return "- No concrete controls were extracted; use only clearly visible generic UI actions."
        return "\n".join(lines[:max_lines])

    def _extract_observed_controls(self, website_analysis: Dict[str, Any], max_items: int = 48) -> List[Dict[str, str]]:
        """Parse observed controls into structured entries without relying on site-specific labels."""
        controls: List[Dict[str, str]] = []
        seen = set()

        def add_control(kind: str, label: str) -> None:
            normalized = " ".join(str(label or "").split()).strip()
            if not normalized:
                return
            key = (kind.lower(), normalized.lower())
            if key in seen:
                return
            seen.add(key)
            controls.append({"kind": kind.lower(), "label": normalized})

        def extract_from_text(text: str) -> None:
            if not text:
                return
            for match in re.findall(r'button\s+"([^"]+)"', text, flags=re.IGNORECASE):
                add_control("button", match)
            for match in re.findall(r'link\s+"([^"]+)"', text, flags=re.IGNORECASE):
                add_control("link", match)
            for match in re.findall(r'(?:textbox|combobox|checkbox|radio)\s+"([^"]+)"', text, flags=re.IGNORECASE):
                add_control("field", match)

            block_patterns = {
                "BUTTONS:": "button",
                "LINKS:": "link",
                "FORM CONTROLS:": "field",
                "VISIBLE OPTIONS:": "option",
            }
            for header, kind in block_patterns.items():
                idx = text.find(header)
                if idx == -1:
                    continue
                block = text[idx:].split("\n\n", 1)[0]
                for raw_line in block.splitlines()[1:]:
                    raw_line = raw_line.strip()
                    if raw_line.startswith("- "):
                        label = raw_line[2:]
                        label = re.sub(r"\s+ref=.*$", "", label).strip()
                        add_control(kind, label)

        structured_controls = website_analysis.get("observed_controls") or []
        if isinstance(structured_controls, list):
            for control in structured_controls:
                if not isinstance(control, dict):
                    continue
                add_control(str(control.get("kind") or "control"), str(control.get("label") or ""))

        extract_from_text(str(website_analysis.get("llm_context") or ""))
        pages = self._task_flow_pages(website_analysis)
        if isinstance(pages, list):
            for page in pages[:12]:
                if not isinstance(page, dict):
                    continue
                for key in ("markdown", "title", "url"):
                    extract_from_text(str(page.get(key) or ""))
                task_fields = page.get("task_fields") or []
                if isinstance(task_fields, list):
                    for field in task_fields:
                        extract_from_text(str(field))

        return controls[:max_items]

    @staticmethod
    def _objective_action_markers(objective: str) -> Dict[str, List[str]]:
        """Return generic action markers derived from objective category, not from a specific site."""
        objective_lower = str(objective or "").lower()
        create_markers = ["create", "new", "add", "build", "publish", "submit", "save"]
        if any(marker in objective_lower for marker in create_markers):
            return {
                "start": ["create", "new", "add", "builder", "start"],
                "commit": ["publish", "save", "submit", "confirm", "finish"],
                "fields": ["name", "title", "description", "type", "category"],
                "builder": ["input", "field", "section", "step", "component", "paragraph", "text"],
            }
        return {
            "start": ["open", "view", "go", "start"],
            "commit": ["save", "submit", "confirm", "continue"],
            "fields": ["name", "search", "type", "filter"],
            "builder": ["field", "option", "section", "item"],
        }

    def _objective_control_candidates(
        self,
        website_analysis: Dict[str, Any],
        objective: str,
    ) -> Dict[str, List[Dict[str, str]]]:
        """Select likely relevant controls from observed evidence using generic objective markers."""
        controls = self._extract_observed_controls(website_analysis)
        markers = self._objective_action_markers(objective)

        buckets: Dict[str, List[Dict[str, str]]] = {
            "start": [],
            "commit": [],
            "fields": [],
            "builder": [],
        }
        for control in controls:
            label = control["label"].lower()
            kind = control["kind"]
            if kind in {"button", "link"} and any(marker in label for marker in markers["start"]):
                buckets["start"].append(control)
            if kind in {"button", "link"} and any(marker in label for marker in markers["commit"]):
                buckets["commit"].append(control)
            if kind in {"field", "option"} and any(marker in label for marker in markers["fields"]):
                buckets["fields"].append(control)
            if kind in {"button", "option"} and any(marker in label for marker in markers["builder"]):
                buckets["builder"].append(control)

        def rank_start(control: Dict[str, str]) -> tuple[int, str]:
            label = control["label"].lower()
            if "create form" in label:
                return (0, label)
            if label == "create":
                return (1, label)
            if "new form" in label:
                return (2, label)
            if "add" in label:
                return (5, label)
            return (9, label)

        def rank_commit(control: Dict[str, str]) -> tuple[int, str]:
            label = control["label"].lower()
            if "publish form" in label:
                return (0, label)
            if "save form" in label:
                return (1, label)
            return (9, label)

        def rank_builder(control: Dict[str, str]) -> tuple[int, str]:
            label = control["label"].lower()
            if "text input" in label:
                return (0, label)
            if "paragraph input" in label:
                return (1, label)
            if "form section" in label:
                return (2, label)
            if "form step" in label:
                return (3, label)
            return (9, label)

        buckets["start"] = sorted(buckets["start"], key=rank_start)
        buckets["commit"] = sorted(buckets["commit"], key=rank_commit)
        buckets["builder"] = sorted(buckets["builder"], key=rank_builder)
        return {key: value[:6] for key, value in buckets.items()}

    def _observed_label_exists(self, label: str, website_analysis: Dict[str, Any]) -> bool:
        """Check whether a quoted label is present in the observed controls."""
        normalized = self._normalize_phrase(label)
        if not normalized:
            return False
        for control in self._extract_observed_controls(website_analysis):
            if normalized == self._normalize_phrase(control["label"]):
                return True
        required_field_labels = website_analysis.get("required_field_labels") or []
        if isinstance(required_field_labels, list):
            for field_label in required_field_labels:
                if normalized == self._normalize_phrase(field_label):
                    return True
        observed_ui = self._observed_ui_evidence(website_analysis)
        if normalized in observed_ui:
            return True
        return False

    def _observed_form_capabilities(self, website_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Infer concrete form-related capabilities from the analyzed site evidence."""
        observed_ui = self._observed_ui_evidence(website_analysis)
        observed_controls = self._extract_observed_controls(website_analysis)
        observed_field_labels = {
            self._normalize_phrase(control.get("label", ""))
            for control in observed_controls
            if control.get("kind") == "field"
        }

        def has(text: str) -> bool:
            return text.lower() in observed_ui

        component_labels = []
        for label in ("text input", "paragraph input", "form step", "form section", "dropdown", "publish form", "create form"):
            if has(label):
                component_labels.append(label)

        required_field_labels = []
        structured_required_labels = website_analysis.get("required_field_labels") or []
        if isinstance(structured_required_labels, list):
            for label in structured_required_labels:
                normalized = " ".join(str(label or "").split()).strip()
                if self._is_plausible_field_label(normalized) and normalized not in required_field_labels:
                    required_field_labels.append(normalized)

        for control in self._extract_observed_controls(website_analysis):
            label = str(control.get("label") or "").strip()
            if (
                control.get("kind") == "field"
                and "*" in label
                and self._is_plausible_field_label(label)
                and label not in required_field_labels
            ):
                required_field_labels.append(label)

        form_type_options = []
        for control in self._extract_observed_controls(website_analysis):
            label = str(control.get("label") or "").strip()
            if control.get("kind") == "option" and label in {"Application", "M&R"} and label not in form_type_options:
                form_type_options.append(label)

        def has_label(label: str) -> bool:
            normalized = self._normalize_phrase(label)
            if normalized in observed_field_labels:
                return True
            return any(normalized == self._normalize_phrase(item) for item in required_field_labels)

        return {
            "has_forms_workflow": has("/forms") or has("form builder") or has("create form"),
            "has_create_form": has("create form") or has("/forms/new"),
            "has_form_name": has_label("Form Name *") or has("form name"),
            "has_description": has_label("Description"),
            "has_form_type": has_label("Form Type *") or has("form type"),
            "has_application_type": has_label("Application Type *") or has("application type"),
            "has_publish_form": has("publish form") or has("publish"),
            "has_save_form": has("save form") or has("save"),
            "has_projects": has("projects"),
            "has_draft": has("draft"),
            "has_status": has("status"),
            "component_labels": component_labels,
            "required_field_labels": required_field_labels[:8],
            "form_type_options": form_type_options[:4],
        }

    @staticmethod
    def _field_action_from_label(label: str) -> str:
        """Convert an observed field label into a high-level scenario step."""
        normalized = " ".join(str(label or "").split()).strip()
        lowered = normalized.lower()
        if not normalized:
            return "Complete the visible required field before continuing."
        if any(token in lowered for token in ("type", "category", "status", "option")):
            return f'Choose a visible option in the "{normalized}" field.'
        return f'Enter the required information in the "{normalized}" field.'

    @staticmethod
    def _sorted_required_field_labels(labels: List[str]) -> List[str]:
        """Order required field labels into a user-achievable create-flow sequence."""
        def rank(label: str) -> tuple[int, str]:
            lowered = " ".join(str(label or "").split()).strip().lower()
            if "name" in lowered or "title" in lowered:
                return (0, lowered)
            if "description" in lowered:
                return (1, lowered)
            if "form type" in lowered:
                return (2, lowered)
            if "application type" in lowered or "project type" in lowered or "category" in lowered:
                return (3, lowered)
            if "type" in lowered:
                return (4, lowered)
            return (5, lowered)

        deduped = []
        seen = set()
        for label in labels:
            normalized = " ".join(str(label or "").split()).strip()
            if self._is_plausible_field_label(normalized) and normalized.lower() not in seen:
                seen.add(normalized.lower())
                deduped.append(normalized)
        return sorted(deduped, key=rank)

    @staticmethod
    def _objective_profile(objective: str) -> Dict[str, Any]:
        """Classify the objective into a generic task profile without site hardcoding."""
        goal = str(objective or "").strip().lower()
        create_markers = [
            "create", "new", "add", "publish", "submit", "build",
            "creer", "créer", "ajouter", "publier", "soumettre", "construire",
        ]
        search_markers = ["search", "find", "lookup", "browse", "filter", "rechercher", "chercher", "filtrer"]
        login_markers = ["login", "sign in", "log in", "authenticate", "connexion", "connecter"]

        if any(marker in goal for marker in create_markers):
            return {
                "kind": "create",
                "strict_done_validation": True,
                "scenario_guidance": (
                    "The scenario should reach a creation flow, enter meaningful required information, "
                    "attempt a visible save/publish/submit action, and then verify an observable outcome."
                ),
                "success_defaults": [
                    "A creation or editor interface is reached and at least one meaningful required input is entered.",
                    "A visible save, publish, submit, or equivalent commit action is attempted.",
                    "A post-submit outcome is visible, such as a success state, confirmation message, redirect, or newly created record state.",
                ],
            }
        if any(marker in goal for marker in login_markers):
            return {
                "kind": "login",
                "strict_done_validation": True,
                "scenario_guidance": "The scenario should complete authentication and verify an authenticated post-login state.",
                "success_defaults": [
                    "Authentication completes successfully.",
                    "A post-login page, dashboard, or authenticated workflow becomes visible.",
                ],
            }
        if any(marker in goal for marker in search_markers):
            return {
                "kind": "search",
                "strict_done_validation": False,
                "scenario_guidance": "The scenario should locate the relevant search or browse workflow and verify visible results.",
                "success_defaults": [
                    "The relevant search or browsing workflow is reached.",
                    "Results or filtered content are visibly displayed.",
                ],
            }
        return {
            "kind": "generic",
            "strict_done_validation": False,
            "scenario_guidance": "The scenario should complete the primary workflow and verify an observable outcome.",
            "success_defaults": [
                f"Task '{objective}' is completed",
                "A visible end-state, result, or confirmation is shown.",
            ],
        }

    def _build_scenario_with_user_actions(
        self,
        persona: Dict[str, Any],
        user_actions: List[str],
        website_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Build a scenario using user-edited actions directly.
        Only use LLM to enhance metadata (name, success_criteria).
        """
        objectif = persona.get("objectif", "Complete the task")
        vitesse = persona.get("vitesse_navigation", "moyenne")
        style = persona.get("style_navigation", "normal")
        objective_profile = self._objective_profile(objectif)
        behavior_profile = self._persona_behavior_profile(persona)

        # Build context sections for metadata generation
        llm_context = self._build_llm_context(website_analysis)
        persona_context = self._build_persona_context(persona)

        # Build a lightweight prompt just for scenario metadata
        prompt = f"""You are enhancing a test scenario with user-provided actions.

## PERSONA
{persona_context}

## WEBSITE CONTEXT
{llm_context}

## USER-PROVIDED ACTIONS (Do NOT modify)
{"".join(f"- {a}\n" for a in user_actions)}

## YOUR TASK

Generate ONLY the scenario metadata (name, success_criteria, description).
DO NOT regenerate the actions - use the user-provided actions exactly as given.
Objective guidance: {objective_profile['scenario_guidance']}
Persona behavior guidance:
- {behavior_profile['pace_phrase']}
- {behavior_profile['verification_phrase']}
- {behavior_profile['wait_phrase']}
- {behavior_profile['recovery_phrase']}

Return JSON with ONLY these fields:
{{
  "name": "A descriptive name for this scenario",
  "description": "One sentence description of what this persona does",
  "success_criteria": [
    "Observable outcome 1",
    "Observable outcome 2"
  ]
}}

IMPORTANT: Do NOT include key_actions in your response - they are already provided by the user.
Return ONLY valid JSON, no other text.
"""

        try:
            messages = [
                SystemMessage(
                    content="""You are a test scenario enhancer. You generate scenario metadata
while respecting pre-defined user actions. Return ONLY valid JSON."""
                ),
                HumanMessage(content=prompt),
            ]

            response = self.llm.invoke(messages)
            response_text = response.content

            # Extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', response_text)
            if json_match:
                metadata = json.loads(json_match.group(0))
            else:
                metadata = json.loads(response_text.strip())

            # Build final scenario with user actions + LLM metadata
            scenario = {
                "name": metadata.get("name", f"{style.title()} User"),
                "objectif": objectif,
                "description": metadata.get("description", f"This persona navigates to accomplish: {objectif}"),
                "key_actions": user_actions[:self.MAX_SCENARIO_STEPS],  # Use user-edited actions directly
                "success_criteria": metadata.get("success_criteria", objective_profile["success_defaults"]),
                "strict_done_validation": objective_profile["strict_done_validation"],
            }

            print(f"✅ Scenario enhanced with user actions")
            return scenario

        except Exception as e:
            print(f"⚠️  Metadata generation failed: {e}, using defaults")
            # Fallback: use user actions with minimal metadata
            return {
                "name": f"{style.title()} User",
                "objectif": objectif,
                "description": f"This persona navigates to accomplish: {objectif}",
                "key_actions": user_actions[:self.MAX_SCENARIO_STEPS],
                "success_criteria": objective_profile["success_defaults"],
                "strict_done_validation": objective_profile["strict_done_validation"],
            }

    def _build_actions_inspiration(self, persona: Dict[str, Any]) -> str:
        """Extract actions_site as inspiration (not to be copied verbatim)."""
        actions = persona.get("actions_site", [])
        if not actions:
            return "No specific actions provided."

        return "\n".join(f"- {a}" for a in actions[:self.MAX_SCENARIO_STEPS])

    @staticmethod
    def _persona_behavior_profile(persona: Dict[str, Any]) -> Dict[str, Any]:
        """Derive behavioral guidance from persona traits without site-specific hardcoding."""
        vitesse = str(persona.get("vitesse_navigation", "moyenne") or "moyenne").strip().lower()
        style = str(persona.get("style_navigation", "normal") or "normal").strip().lower()
        tolerance = str(persona.get("tolerance_erreurs", "haute") or "haute").strip().lower()
        try:
            patience = int(float(persona.get("patience_attente_sec", 8) or 8))
        except (TypeError, ValueError):
            patience = 8

        patient = patience >= 12
        impatient = patience <= 4
        careful = "prudent" in style or tolerance in {"faible", "low"}
        impulsive = "impulsif" in style or "impulsive" in style
        fast = vitesse == "rapide"
        slow = vitesse in {"lente", "lent"}

        pace_phrase = "Move quickly through the shortest visible path."
        if slow or careful:
            pace_phrase = "Move deliberately and make sure each visible state is stable before continuing."
        elif not fast:
            pace_phrase = "Follow a balanced pace and adapt to the visible workflow."

        verification_phrase = "Verify visible selections and outcomes before committing the final action."
        if impulsive and not careful:
            verification_phrase = "Avoid extra checks unless the interface clearly requires them."
        elif not careful:
            verification_phrase = "Do a light visible confirmation before the final action."

        wait_phrase = "Change strategy quickly if the interface does not react."
        if patient:
            wait_phrase = "Allow the visible interface a little time to update before changing strategy."
        elif not impatient:
            wait_phrase = "Wait briefly for visible state changes when the workflow appears to be progressing."

        recovery_phrase = "Recover calmly from small UI delays and continue with the strongest visible next step."
        if impulsive and impatient:
            recovery_phrase = "Prefer the most direct visible recovery path instead of extended troubleshooting."
        elif careful:
            recovery_phrase = "If something changes unexpectedly, re-check the visible state before retrying."

        return {
            "pace_phrase": pace_phrase,
            "verification_phrase": verification_phrase,
            "wait_phrase": wait_phrase,
            "recovery_phrase": recovery_phrase,
            "patient": patient,
            "careful": careful,
            "impulsive": impulsive,
        }

    def _should_prefer_evidence_first_scenario(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
    ) -> bool:
        """Prefer deterministic scenarios when the site exposes a clear form workflow."""
        objective = str(persona.get("objectif", "")).strip()
        profile = self._objective_profile(objective)
        capabilities = self._observed_form_capabilities(website_analysis)
        candidates = self._objective_control_candidates(website_analysis, objective)
        observed_ui = self._observed_ui_evidence(website_analysis)
        has_field_evidence = bool(
            capabilities["has_form_name"]
            or capabilities["has_form_type"]
            or capabilities.get("required_field_labels")
            or candidates.get("fields")
        )
        has_creation_entry = bool(
            capabilities["has_create_form"]
            or candidates.get("start")
            or "/forms/new" in observed_ui
            or "create form" in observed_ui
        )
        has_completion_evidence = bool(
            capabilities["has_publish_form"]
            or capabilities["has_save_form"]
            or candidates.get("commit")
            or capabilities.get("component_labels")
        )
        return bool(
            profile["kind"] == "create"
            and capabilities["has_forms_workflow"]
            and has_creation_entry
            and (has_field_evidence or has_completion_evidence)
        )

    def _build_evidence_first_scenario(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build a realistic scenario directly from observed site capabilities."""
        objectif = persona.get("objectif", "Complete the task")
        vitesse = persona.get("vitesse_navigation", "moyenne")
        style = persona.get("style_navigation", "normal")
        objective_profile = self._objective_profile(objectif)
        capabilities = self._observed_form_capabilities(website_analysis)

        actions = self._build_evidence_based_actions(website_analysis, objectif, persona)
        success_criteria = self._build_evidence_based_success_criteria(website_analysis, objectif)

        candidates = self._objective_control_candidates(website_analysis, objectif)

        if vitesse == "rapide":
            name = "Direct Form Creation"
        elif style == "prudent":
            name = "Careful Form Setup"
        elif style == "impulsif":
            name = "Fast Form Attempt"
        else:
            name = "Form Creation Workflow"

        detail_bits: List[str] = []
        if candidates["fields"]:
            detail_bits.append("using visible required fields")
        elif capabilities["has_form_name"]:
            detail_bits.append("entering required form details")
        if any("type" in item["label"].lower() for item in candidates["fields"]):
            detail_bits.append("choosing a visible form type")
        if capabilities["component_labels"]:
            detail_bits.append("adding a visible builder component")
        if candidates["commit"] or capabilities["has_publish_form"]:
            detail_bits.append("reaching the publish action")

        if detail_bits:
            description = (
                f"This persona works through the observed form creation flow by "
                + ", ".join(detail_bits[:-1] + [detail_bits[-1]])
                + "."
            )
        else:
            description = f"This persona navigates the visible workflow to accomplish: {objectif}"

        return {
            "name": name,
            "objectif": objectif,
            "description": description,
            "key_actions": actions[:self.MAX_SCENARIO_STEPS],
            "success_criteria": success_criteria[:self.MAX_SUCCESS_CRITERIA],
            "strict_done_validation": objective_profile["strict_done_validation"],
        }

    @staticmethod
    def _actions_are_user_curated(persona: Dict[str, Any]) -> bool:
        source = str(persona.get("actions_site_source") or "").strip().lower()
        return source in {"user", "manual", "edited"}

    def generate(self, persona: Dict[str, Any], website_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate a structured scenario for the ReAct agent.

        Args:
            persona: Persona dict from PersonaGenerator
            website_analysis: Website analysis from WebsiteAnalyzer

        Returns:
            Scenario dict with name, objectif, key_actions, success_criteria
        """
        print(f"\n📝 Generating scenario for persona: {persona.get('nom', 'Unknown')}...")

        # Extract key persona attributes
        nom = persona.get("nom", "Unknown")
        objectif = persona.get("objectif", "Complete the task")
        vitesse = persona.get("vitesse_navigation", "moyenne")
        style = persona.get("style_navigation", "normal")
        objective_profile = self._objective_profile(objectif)

        # Check if user has already edited and saved actions
        user_edited_actions = persona.get("actions_site", [])
        if (
            self._actions_are_user_curated(persona)
            and user_edited_actions
            and isinstance(user_edited_actions, list)
            and len(user_edited_actions) > 0
        ):
            print(f"✅ Using user-edited actions ({len(user_edited_actions)} actions)")
            # Skip LLM generation of actions, use user edits directly
            return self._build_scenario_with_user_actions(persona, user_edited_actions, website_analysis)

        force_controls_grounding = self._should_prefer_evidence_first_scenario(persona, website_analysis)
        if force_controls_grounding:
            scenario = self._build_evidence_first_scenario(persona, website_analysis)
            scenario = self._validate_scenario(scenario, persona, website_analysis)
            print(f"✅ Scenario generated from observed controls: {scenario.get('name', 'Unnamed')}")
            print(f"   Actions: {len(scenario.get('key_actions', []))} steps")
            print(f"   Success criteria: {len(scenario.get('success_criteria', []))} items")
            return scenario

        # Build context sections for LLM (only if generating new actions)
        llm_context = self._build_llm_context(website_analysis)
        persona_context = self._build_persona_context(persona)
        actions_inspiration = self._build_actions_inspiration(persona)
        evidence_brief = self._objective_site_brief(website_analysis, objectif)
        controls_catalog = self._observed_controls_catalog(website_analysis)
        capabilities = self._observed_form_capabilities(website_analysis)
        behavior_profile = self._persona_behavior_profile(persona)
        required_fields_catalog = "\n".join(
            f'- "{label}"' for label in capabilities.get("required_field_labels", [])
        ) or "- No explicit required field labels were extracted."

        # Build the prompt
        prompt = f"""You are generating a test scenario for a ReAct agent that will navigate a website.

## PERSONA
{persona_context}

## WEBSITE CONTEXT
{llm_context}

## OBSERVED SITE EVIDENCE MOST RELEVANT TO THE OBJECTIVE
{evidence_brief}

## OBSERVED CONTROLS AND REACHABLE UI ELEMENTS
{controls_catalog}

## OBSERVED REQUIRED FIELD LABELS
{required_fields_catalog}

## PERSONA BEHAVIOR GUIDANCE
- {behavior_profile['pace_phrase']}
- {behavior_profile['verification_phrase']}
- {behavior_profile['wait_phrase']}
- {behavior_profile['recovery_phrase']}

## ACTION INSPIRATION (reference only)
The persona has these suggested actions (use as inspiration, do NOT copy verbatim):
{actions_inspiration}

## YOUR TASK

Generate a scenario with this exact JSON structure:

{{
  "name": "A descriptive name like 'Quick Mobile Shopper' or 'Careful Price Comparator'",
  "objectif": "{objectif}",
  "description": "One sentence describing what this persona does on the website",
  "key_actions": [
    // 5-10 HIGH LEVEL steps in plain language
    // MUST be WHAT to do, NOT HOW to do it
    // NO CSS selectors, NO XPath, NO page.click(), NO code
    // NO fixed waits, NO hover assumptions, NO page-title verification
    // Examples of GOOD steps:
    //   - "Log in with provided credentials"
    //   - "Search for a product using the search bar"
    //   - "Compare prices across different options"
    //   - "Add selected item to cart"
    //   - "Proceed to checkout and enter shipping info"
    // Examples of BAD steps (DO NOT generate these):
    //   - "await page.click('#login-btn')"
    //   - "Fill input[name=username] with 'john'"
    //   - "Click element at XPath //button[@id='submit']"
  ],
  "success_criteria": [
    // 2-4 observable outcomes proving the objective was achieved
    // Examples:
    //   - "Order confirmation page is displayed"
    //   - "Shopping cart shows the selected item"
    //   - "User dashboard shows the new position"
  ],
  "strict_done_validation": false
}}

## BEHAVIORAL ADAPTATION RULES

Adapt the key_actions to match the persona's behavioral style:

- If vitesse_navigation = "rapide":
  → Use fewer steps (5-7), more direct path
  → Skip unnecessary comparison/verification steps
  → Focus on getting to the goal quickly

- If vitesse_navigation = "lente":
  → Use more steps (8-10), thorough exploration
  → Add verification steps only when the site context supports them
  → Add comparison steps only when multiple visible options are plausible

- If style_navigation = "impulsif":
  → Skip research and comparison steps
  → Go with first reasonable option
  → Use concise, direct action phrasing

- If style_navigation = "prudent":
  → Add "Verify" and "Check" steps only when supported by the site context
  → Add comparison or cross-check steps only when multiple visible paths are plausible
  → Use phrasing that emphasizes caution without inventing unavailable features

## CRITICAL CONSTRAINTS

1. The "objectif" field MUST be exactly: "{objectif}"
   Do NOT modify it. Do NOT rephrase it. Use it verbatim.

2. Steps must be HIGH-LEVEL what-to-do instructions.
   The ReAct agent will figure out HOW using its tools.

3. Steps should reflect the persona's behavioral style above.
4. Keep the steps adaptable to the actual site state; do not assume one exact menu label or one hardcoded workflow unless the website context clearly names it.
5. Objective-specific guidance: {objective_profile['scenario_guidance']}
6. For creation objectives, do not stop at navigation alone. Include entering meaningful inputs and verifying a visible post-submit outcome.
7. If a quoted label, option, status, prefilled value, navigation placement, or attached-data requirement is not explicitly supported by the website context, rewrite it into generic visible-language instead of inventing details.
8. Do not assume top navigation, sidebar placement, pre-filled fields, specific dropdown options, linked records, or exact draft wording unless the website context explicitly shows them.
9. Do not invent record names, project names, account names, status labels, or workflow branches. If the evidence does not show the exact label, use generic wording like "the relevant record", "the visible status", or "the creation workflow".
10. Prefer steps that can be completed from visible website evidence plus the objective alone. If the site evidence supports forms but not projects, keep the flow about forms rather than inventing a project-selection prerequisite.
11. Use the observed controls catalog as the source of truth for what a user can actually do. If a button, link, field, or workflow is not represented there or clearly implied by the site context, do not build the scenario around it.
12. A real user must be able to plausibly complete this scenario on the current website. Prefer reachable actions like visible create/publish/form-type controls over hidden fields, inferred statuses, or speculative pages.
13. If the site exposes a builder page with concrete controls, anchor the scenario to those concrete controls rather than generic builder assumptions like hidden status fields, drag-and-drop, preview, or project-link verification unless they are explicitly observed.
14. If the observed evidence includes explicit required field labels, preserve those labels in the scenario steps instead of replacing them with vague phrases like "the relevant field".
15. If completing one required field could reveal another required field, include a step that tells the agent to complete any newly visible required field before adding content, publishing, or navigating away.
16. Prefer an executable sequence over a polished one: every step should help the agent move from one visible state to the next without guessing hidden branches.

17. Return ONLY valid JSON. No prose. No markdown code fences.
   Your entire response must be parseable as JSON.

Generate the scenario now:
"""

        if force_controls_grounding:
            prompt += """

## EXTRA REQUIREMENT FOR THIS SITE
The analyzed website exposes a concrete form workflow. Build the scenario from the observed forms workflow and observed controls instead of inventing a generic one.
"""

        try:
            messages = [
                SystemMessage(
                    content="""You are a test scenario designer. You create structured scenarios
that guide autonomous agents. You always return valid JSON only, no additional text.
Steps must be high-level 'what to do' instructions, never 'how to do it' code."""
                ),
                HumanMessage(content=prompt),
            ]

            response = self.llm.invoke(messages)
            response_text = response.content

            # Extract JSON from response (handle markdown code fences if present)
            json_match = re.search(r'\{[\s\S]*\}', response_text)
            if json_match:
                scenario = json.loads(json_match.group(0))
            else:
                # Try to parse the whole response as JSON
                scenario = json.loads(response_text.strip())

            # Validate and normalize the scenario
            scenario = self._validate_scenario(scenario, persona, website_analysis)

            print(f"✅ Scenario generated: {scenario.get('name', 'Unnamed')}")
            print(f"   Actions: {len(scenario.get('key_actions', []))} steps")
            print(f"   Success criteria: {len(scenario.get('success_criteria', []))} items")

            return scenario

        except json.JSONDecodeError as e:
            print(f"⚠️  JSON parsing failed: {e}")
            print(f"   Raw response: {response_text[:500]}...")
            return self._fallback_scenario(persona, website_analysis)

        except Exception as e:
            print(f"❌ Scenario generation failed: {e}")
            return self._fallback_scenario(persona, website_analysis)

    def _validate_scenario(
        self,
        scenario: Dict[str, Any],
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate and normalize the generated scenario.

        Ensures:
        - objectif matches persona objectif exactly
        - key_actions is a list of strings
        - success_criteria is a list of strings
        - Missing fields get safe defaults
        """
        # Force objectif to match persona exactly — no exceptions
        persona_objectif = persona.get("objectif", "Complete the task")
        objective_profile = self._objective_profile(persona_objectif)
        scenario["objectif"] = persona_objectif

        # Validate key_actions
        key_actions = scenario.get("key_actions", [])
        if not isinstance(key_actions, list):
            key_actions = []
        key_actions = [str(a) for a in key_actions if isinstance(a, str) and a.strip()]
        if not key_actions:
            # Use actions_site as fallback
            key_actions = list(persona.get("actions_site", ["Complete the objective"]))
        # Keep scenarios compact but allow full create/publish/verify flows.
        scenario["key_actions"] = self._sanitize_key_actions(
            key_actions,
            website_analysis,
            persona.get("website_url", ""),
            persona_objectif,
        )[:self.MAX_SCENARIO_STEPS]
        scenario["key_actions"] = self._adapt_actions_to_persona_behavior(
            scenario["key_actions"],
            persona,
            persona_objectif,
        )[:self.MAX_SCENARIO_STEPS]

        # Validate success_criteria
        success_criteria = scenario.get("success_criteria", [])
        if not isinstance(success_criteria, list):
            success_criteria = []
        success_criteria = [str(c) for c in success_criteria if isinstance(c, str) and c.strip()]
        if not success_criteria:
            success_criteria = objective_profile["success_defaults"]
        scenario["success_criteria"] = self._sanitize_key_actions(
            success_criteria,
            website_analysis,
            persona.get("website_url", ""),
            persona_objectif,
        )[:self.MAX_SUCCESS_CRITERIA]

        # Ensure name exists
        if not scenario.get("name"):
            vitesse = persona.get("vitesse_navigation", "moyenne")
            style = persona.get("style_navigation", "normal")
            if vitesse == "rapide":
                scenario["name"] = "Quick Navigator"
            elif style == "prudent":
                scenario["name"] = "Careful Explorer"
            else:
                scenario["name"] = "Standard User"

        # Ensure description exists
        if not scenario.get("description"):
            scenario["description"] = f"This persona navigates to accomplish: {persona_objectif}"

        # Ensure strict_done_validation is boolean, with objective-aware defaults.
        if "strict_done_validation" not in scenario:
            scenario["strict_done_validation"] = objective_profile["strict_done_validation"]
        else:
            scenario["strict_done_validation"] = bool(scenario.get("strict_done_validation", False))

        issues = self._scenario_quality_issues(
            scenario["key_actions"],
            website_analysis,
            persona_objectif,
        )
        if issues:
            print("⚠️  Scenario actions were not achievable enough from observed site evidence:")
            for issue in issues[:6]:
                print(f"   - {issue}")
            scenario["key_actions"] = self._build_evidence_based_actions(
                website_analysis,
                persona_objectif,
                persona,
            )[:self.MAX_SCENARIO_STEPS]
            scenario["success_criteria"] = self._build_evidence_based_success_criteria(
                website_analysis,
                persona_objectif,
            )[:self.MAX_SUCCESS_CRITERIA]

        # Final create-flow guard: keep generated scenarios ordered and executable.
        if objective_profile["kind"] == "create":
            refreshed_issues = self._scenario_quality_issues(
                scenario["key_actions"],
                website_analysis,
                persona_objectif,
            )
            if refreshed_issues:
                scenario["key_actions"] = self._build_evidence_based_actions(
                    website_analysis,
                    persona_objectif,
                    persona,
                )[:self.MAX_SCENARIO_STEPS]
                scenario["success_criteria"] = self._build_evidence_based_success_criteria(
                    website_analysis,
                    persona_objectif,
                )[:self.MAX_SUCCESS_CRITERIA]

        return scenario

    def _fallback_scenario(self, persona: Dict[str, Any], website_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Return a minimal valid scenario if LLM fails.
        Uses persona actions_site directly as key_actions.
        """
        print("⚠️  Using fallback scenario template...")

        objectif = persona.get("objectif", "Complete the task")
        actions_site = persona.get("actions_site", [])
        objective_profile = self._objective_profile(objectif)

        # Use actions_site as key_actions, or generate generic steps
        if actions_site:
            key_actions = list(actions_site[:self.MAX_SCENARIO_STEPS])
        else:
            key_actions = self._default_key_actions(website_analysis, persona.get("website_url", ""), objectif)

        vitesse = persona.get("vitesse_navigation", "moyenne")
        style = persona.get("style_navigation", "normal")

        if vitesse == "rapide":
            name = "Quick Navigator"
        elif style == "prudent":
            name = "Careful Explorer"
        elif style == "impulsif":
            name = "Impulsive User"
        else:
            name = "Standard User"

        scenario = {
            "name": name,
            "objectif": objectif,
            "description": f"This persona navigates to accomplish: {objectif}",
            "key_actions": key_actions,
            "success_criteria": objective_profile["success_defaults"],
            "strict_done_validation": objective_profile["strict_done_validation"],
        }

        print(f"✅ Fallback scenario created: {name}")
        return scenario

    @staticmethod
    def _site_evidence_text(website_analysis: Dict[str, Any]) -> str:
        parts = []
        for key in ("llm_context", "primary_purpose", "description", "navigation_patterns"):
            value = website_analysis.get(key)
            if value:
                parts.append(str(value))
        for key in ("key_features", "user_actions", "forms_and_inputs", "user_pain_points"):
            values = website_analysis.get(key) or []
            if isinstance(values, list):
                parts.extend(str(v) for v in values if str(v).strip())
        return " ".join(parts).lower()

    @staticmethod
    def _normalize_phrase(value: str) -> str:
        return " ".join(str(value or "").strip().lower().split())

    def _objective_mentions_term(self, objective: str, term: str) -> bool:
        return self._normalize_phrase(term) in self._normalize_phrase(objective)

    def _neutralize_unsupported_specifics(
        self,
        text: str,
        observed_ui: str,
        objective: str,
    ) -> str:
        """Remove invented labels, record names, and branches not backed by the site evidence."""
        normalized_objective = self._normalize_phrase(objective)

        if "project" in text.lower() and "project" not in observed_ui and "project" not in normalized_objective:
            text = re.sub(
                r"\bclick the ['\"]?projects['\"]? tab\b",
                "Open the visible workflow area that leads toward the objective",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"\bscan the project list for .+?(?:before proceeding)?\.?$",
                "Scan the visible records for the relevant target context before proceeding",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"\bclick the project name to open its form management view\b",
                "Open the relevant visible record if the workflow requires selecting one",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"\bproject (?:name|context)\b",
                "target context",
                text,
                flags=re.IGNORECASE,
            )

        if re.search(r"\bproject [A-Z0-9][\w-]*\b", text) and re.search(r"\bproject [A-Z0-9][\w-]*\b", text).group(0).lower() not in observed_ui:
            text = re.sub(r"\bproject [A-Z0-9][\w-]*\b", "the relevant project", text)

        if re.search(r"\bcreate new form\b", text, flags=re.IGNORECASE) and "create new form" not in observed_ui:
            text = re.sub(r"\bcreate new form\b", "the visible form creation action", text, flags=re.IGNORECASE)

        if re.search(r"\bforms?\b", text, flags=re.IGNORECASE) and "forms" in observed_ui:
            text = re.sub(
                r"\bclick the ['\"]?forms['\"]? icon in the top navigation bar\b",
                "Use the visible navigation to open the forms workflow",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"\bselect ['\"]?create new form['\"]? from the dropdown menu\b",
                "Use the visible action that starts a new form",
                text,
                flags=re.IGNORECASE,
            )

        if re.search(r"\bactive\b", text, flags=re.IGNORECASE) and "active" not in observed_ui:
            text = re.sub(
                r"\bverify the form status is ['\"]?active['\"]? before adding components\b",
                "Verify that the visible status matches the intended ready state before continuing",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(r"['\"]?active['\"]?", "the intended ready state", text, flags=re.IGNORECASE)

        text = re.sub(
            r"\bselect the relevant option from the dropdown\b",
            "Open the visible required field and choose one of the visible options if it is required",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bopen the relevant navigation path if it is visible\b",
            "Continue with the next visible step in the current workflow",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bclick the relevant option to initiate form setup\b",
            "Use the visible action that starts a new form",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\breview the form builder title field before typing\b",
            "Review the visible form name field before typing",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bclick the relevant option to add components\b",
            "Use one of the visible builder controls to add form content",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bdrag a field component into the form canvas\b",
            "Add a visible field or component using the available builder controls",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bclick ['\"]?publish['\"]? to confirm form status\b",
            "Click 'Publish Form' when the visible required details are complete",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bverify the form appears as ['\"]?active['\"]? in the list\b",
            "Verify that the created form appears in a visible saved or published state",
            text,
            flags=re.IGNORECASE,
        )

        text = re.sub(
            r"\blook for the ['\"]?create new form['\"]? button in the sidebar or main action panel\b",
            "Look for the visible action that starts the form creation workflow",
            text,
            flags=re.IGNORECASE,
        )

        text = re.sub(
            r"\bclick the ['\"]?projects['\"]? tab in the top navigation bar\b",
            "Use the visible navigation to reach the workflow area most relevant to the objective",
            text,
            flags=re.IGNORECASE,
        )

        if re.search(r"\bdrag\b.+\bcomponent library\b.+\bcanvas\b", text, flags=re.IGNORECASE):
            text = "Add a visible field or component to the form using the available builder controls"

        if re.search(r"\breplace\b.+\bdropdown\b", text, flags=re.IGNORECASE):
            if "dropdown" in observed_ui:
                text = "If the current field type does not render correctly, switch to another visible field type such as Dropdown only if that option is available"
            else:
                text = "If the current field does not render correctly, use another visible field option only if the interface clearly offers one"

        if re.search(r"\bpreview\b", text, flags=re.IGNORECASE) and "preview" not in observed_ui:
            if "publish form" in observed_ui:
                text = "Use the visible publish action only after the form details are ready, then verify the resulting form state"
            else:
                text = "Use the visible save or confirm action when the form details are ready, then verify the resulting form state"

        if re.search(r"\bproject tags?\b", text, flags=re.IGNORECASE) and "project tag" not in observed_ui and "project tags" not in observed_ui:
            text = re.sub(r"\bproject tags?\b", "the relevant visible field", text, flags=re.IGNORECASE)

        if re.search(r"\bsave\b", text, flags=re.IGNORECASE) and "save" not in observed_ui and "publish" in observed_ui:
            text = re.sub(r"\bsave\b", "publish", text, flags=re.IGNORECASE)

        return text

    def _sanitize_key_actions(
        self,
        actions: List[str],
        website_analysis: Dict[str, Any],
        website_url: str,
        objective: str = "",
    ) -> List[str]:
        cleaned: List[str] = []
        evidence_text = self._site_evidence_text(website_analysis)
        observed_ui = self._observed_ui_evidence(website_analysis)
        observed_field_labels = {
            self._normalize_phrase(control["label"])
            for control in self._extract_observed_controls(website_analysis)
            if control.get("kind") == "field"
        }
        for action in actions:
            text = " ".join(str(action).split())
            if not text:
                continue
            text = re.sub(r"https?://\S+", website_url or "the website", text)
            text = re.sub(r"^\d+[.)]\s*", "", text)
            text = self._neutralize_unsupported_specifics(text, observed_ui, objective)
            normalized_text = self._normalize_phrase(text)
            preserves_observed_field = any(label and label in normalized_text for label in observed_field_labels)
            if re.search(r"\bsave as draft\b", text, flags=re.IGNORECASE) and "save as draft" not in observed_ui:
                if "save form" in observed_ui:
                    text = re.sub(r"\bsave as draft\b", "Save Form", text, flags=re.IGNORECASE)
                else:
                    text = re.sub(r"\bsave as draft\b", "save the form", text, flags=re.IGNORECASE)
            if re.search(r"\bsubmit\b", text, flags=re.IGNORECASE) and "submit" not in observed_ui and "publish" in observed_ui:
                text = re.sub(r"\bsubmit\b", "publish", text, flags=re.IGNORECASE)
            text = re.sub(
                r"^type\s+(.+?)\s+in\s+the\s+form\s+type$",
                r"Open the form type field and choose \1 if it is available",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"^select\s+(.+?)\s+in\s+the\s+form\s+type$",
                r"Open the form type field and choose \1 if it is available",
                text,
                flags=re.IGNORECASE,
            )
            quoted = re.findall(r"['\"]([^'\"]{2,60})['\"]", text)
            for item in quoted:
                if not self._observed_label_exists(item, website_analysis) and item.strip().lower() not in evidence_text:
                    text = text.replace(f"'{item}'", "the relevant option")
                    text = text.replace(f'"{item}"', "the relevant option")
            unsupported_form_type = re.search(
                r"select\s+(.+?)\s+from\s+the\s+form\s+type\s+dropdown",
                text,
                flags=re.IGNORECASE,
            )
            if unsupported_form_type:
                requested_option = unsupported_form_type.group(1).strip(" .")
                if requested_option.lower() not in observed_ui:
                    text = "Open the form type field and choose the relevant visible option if it is available"
            unsupported_form_type_alt = re.search(
                r"choose\s+(.+?)\s+from\s+the\s+form\s+type",
                text,
                flags=re.IGNORECASE,
            )
            if unsupported_form_type_alt:
                requested_option = unsupported_form_type_alt.group(1).strip(" .")
                if requested_option.lower() not in observed_ui:
                    text = "Open the form type field and choose the relevant visible option if it is available"
            unsupported_application_type = re.search(
                r"(?:choose|select)\s+(.+?)\s+from\s+the\s+application\s+type",
                text,
                flags=re.IGNORECASE,
            )
            if unsupported_application_type:
                requested_option = unsupported_application_type.group(1).strip(" .")
                if requested_option.lower() not in observed_ui:
                    text = "Open the application type field and choose one of the visible options if it is required."
            if re.search(r"\bdraft\b", text, flags=re.IGNORECASE) and "draft" not in observed_ui:
                text = re.sub(
                    r"confirm\s+the\s+relevant\s+status\s+indicator\s+is\s+visible",
                    "confirm that the visible status indicator matches the saved state",
                    text,
                    flags=re.IGNORECASE,
                )
                text = re.sub(
                    r"\bdraft\b",
                    "the saved state",
                    text,
                    flags=re.IGNORECASE,
                )
            if "top navigation" in text.lower() and "top navigation" not in observed_ui:
                text = re.sub(r"\btop navigation bar\b", "visible navigation", text, flags=re.IGNORECASE)
                text = re.sub(r"\btop navigation\b", "visible navigation", text, flags=re.IGNORECASE)
            if "sidebar" in text.lower() and "sidebar" not in observed_ui:
                text = re.sub(r"\bsidebar menu\b", "visible navigation", text, flags=re.IGNORECASE)
                text = re.sub(r"\bsidebar\b", "visible navigation", text, flags=re.IGNORECASE)
            if re.search(r"\b(correct|specific|exact)\s+(project|record|account|item)\b", text, flags=re.IGNORECASE):
                text = re.sub(
                    r"\bscan .+?\b(correct|specific|exact)\s+(project|record|account|item)\b.+$",
                    "Scan the visible records for the relevant target before proceeding",
                    text,
                    flags=re.IGNORECASE,
                )
            if re.search(r"\bclick the (project|record|account|item) name\b", text, flags=re.IGNORECASE):
                text = re.sub(
                    r"\bclick the (project|record|account|item) name\b",
                    "Open the relevant visible record",
                    text,
                    flags=re.IGNORECASE,
                )
            if re.search(r"\bstatus\b", text, flags=re.IGNORECASE) and not re.search(r"\bstatus\b", observed_ui, flags=re.IGNORECASE):
                text = re.sub(
                    r"\bverify (?:the )?.+?\bstatus\b.+$",
                    "Verify that the visible state matches the intended outcome before continuing",
                    text,
                    flags=re.IGNORECASE,
                )
            if re.search(r"\bproject tag\b", text, flags=re.IGNORECASE) and "project tag" not in observed_ui:
                text = re.sub(
                    r".*\bproject tag\b.*",
                    "Use the relevant visible field only if it is clearly available in the creation workflow",
                    text,
                    flags=re.IGNORECASE,
                )
            if re.search(r"\bpre-?filled\b", text, flags=re.IGNORECASE) and "pre-fill" not in observed_ui and "pre fill" not in observed_ui:
                text = re.sub(
                    r"\bverify\b.+?\bpre-?filled\b.+$",
                    "Verify that the visible required fields are ready for input before continuing",
                    text,
                    flags=re.IGNORECASE,
                )
            if re.search(r"\battached\b", text, flags=re.IGNORECASE) and "attach" not in observed_ui:
                text = re.sub(
                    r"\bclick\b.+?\bonly after confirming.+attached.*$",
                    "Use the visible submit or publish action only after the required information is complete",
                    text,
                    flags=re.IGNORECASE,
                )
            if re.search(r"\bpause briefly\b", text, flags=re.IGNORECASE):
                text = re.sub(
                    r"pause briefly for the next state to appear before deciding how to continue",
                    "Continue when the next visible state becomes available",
                    text,
                    flags=re.IGNORECASE,
                )
            if re.search(r"\bwithout reviewing validation messages\b", text, flags=re.IGNORECASE):
                text = re.sub(
                    r"\bclick\b.+?\bwithout reviewing validation messages\b",
                    "Continue with the visible next action once the interface is ready",
                    text,
                    flags=re.IGNORECASE,
                )
            if re.search(r"\bgive up if preview fails after two attempts\b", text, flags=re.IGNORECASE):
                text = "Stop if the expected confirmation or next state never becomes available after a reasonable attempt"
            if re.search(r"\brelevant option\b", text, flags=re.IGNORECASE) and not preserves_observed_field:
                if "create form" in observed_ui and re.search(r"\b(new form|form setup|start a new form)\b", text, flags=re.IGNORECASE):
                    text = "Use the visible 'Create Form' action to start a new form."
                elif "form type" in text.lower():
                    text = "Open the form type field and choose one of the visible options if it is required."
                else:
                    text = "Continue with the strongest visible next action in the current workflow."
            if re.search(r"\brelevant navigation path\b", text, flags=re.IGNORECASE):
                text = "Continue with the next visible step in the current workflow."
            if re.search(r"\bactive\b", text, flags=re.IGNORECASE) and "active" not in observed_ui:
                text = re.sub(r"\bactive\b", "a visible saved or published state", text, flags=re.IGNORECASE)
            if re.search(r"\bdrag\b", text, flags=re.IGNORECASE) and "drag" not in observed_ui and "drop" not in observed_ui:
                text = "Add a visible field or component using the available builder controls."
            if re.search(r"\bpublish\b", text, flags=re.IGNORECASE) and "publish form" in observed_ui and "publish form" not in text.lower():
                text = re.sub(r"\bpublish\b", "Publish Form", text, flags=re.IGNORECASE)
            text = re.sub(r"\bpublish or publish\b", "publish", text, flags=re.IGNORECASE)
            text = re.sub(r"\bhover\b", "open", text, flags=re.IGNORECASE)
            text = re.sub(r"\bwait \d+ seconds?\b", "wait briefly", text, flags=re.IGNORECASE)
            text = re.sub(r"\bpage title\b", "visible page state", text, flags=re.IGNORECASE)
            text = re.sub(r"\brefresh\b", "use a visible recovery path", text, flags=re.IGNORECASE)
            text = re.sub(r"\s+", " ", text).strip()
            if text and not text.endswith("."):
                text += "."
            cleaned.append(text)
        cleaned = list(dict.fromkeys(cleaned))
        cleaned = self._ensure_objective_alignment(cleaned, objective)
        return cleaned or self._default_key_actions(website_analysis, website_url, objective)

    def _ensure_objective_alignment(self, actions: List[str], objective: str) -> List[str]:
        profile = self._objective_profile(objective)
        aligned = list(actions)
        joined = " ".join(actions).lower()

        if profile["kind"] == "create":
            if not any(token in joined for token in ["create", "new", "editor", "builder", "form", "publish", "save", "submit"]):
                aligned.insert(0, "Reach the creation or editor workflow that supports the objective.")
            if not any(token in joined for token in ["enter", "fill", "provide", "select", "complete"]):
                aligned.append("Enter meaningful required information using the visible input fields.")
            if not any(token in joined for token in ["save", "publish", "submit", "confirm"]):
                aligned.append("Use the visible save, publish, submit, or confirm action when the required information is ready.")
            if not any(token in joined for token in ["verify", "confirm", "success", "result", "created"]):
                aligned.append("Verify that a visible post-submit result, confirmation, or created-record state appears.")

        return list(dict.fromkeys(aligned))[:self.MAX_SCENARIO_STEPS]

    def _adapt_actions_to_persona_behavior(
        self,
        actions: List[str],
        persona: Dict[str, Any],
        objective: str,
    ) -> List[str]:
        """Tune action phrasing/order so generated scenarios reflect persona behavior."""
        adapted = [str(action).strip() for action in actions if str(action).strip()]
        if not adapted:
            return adapted

        profile = self._persona_behavior_profile(persona)
        objective_profile = self._objective_profile(objective)
        lowered_actions = [action.lower() for action in adapted]

        if profile["careful"]:
            verification_step = (
                "Pause when the visible interface changes and verify the newly visible state before the next major action."
            )
            if objective_profile["kind"] == "create":
                commit_idx = next(
                    (
                        idx for idx, text in enumerate(lowered_actions)
                        if any(token in text for token in ("save", "publish", "submit", "confirm"))
                    ),
                    None,
                )
                if commit_idx is not None and not any("verify the newly visible state" in text for text in lowered_actions):
                    adapted.insert(commit_idx, verification_step)
            elif not any("verify the newly visible state" in text for text in lowered_actions):
                adapted.append(verification_step)

        if profile["patient"] and not any("wait for the visible state" in text for text in lowered_actions):
            adapted.append("Wait for the visible state to update when the workflow appears to be progressing before changing strategy.")

        if profile["impulsive"] and not profile["careful"]:
            filtered: List[str] = []
            for action in adapted:
                lowered = action.lower()
                if "compare" in lowered or "cross-check" in lowered:
                    continue
                filtered.append(action)
            adapted = filtered

        return list(dict.fromkeys(adapted))[:self.MAX_SCENARIO_STEPS]

    def _default_key_actions(self, website_analysis: Dict[str, Any], website_url: str, objective: str = "") -> List[str]:
        feature = ""
        features = website_analysis.get("key_features") or []
        if isinstance(features, list) and features:
            feature = str(features[0]).strip()
        feature_suffix = f" related to {feature}" if feature else ""
        base_actions = [
            f"Open {website_url or 'the website'} and identify the main path toward the goal.",
            f"Use the navigation or visible workflow area{feature_suffix}.",
            "Complete the primary task flow using the visible interface.",
            "Confirm that the expected result appears in the current workflow state.",
        ]
        return self._ensure_objective_alignment(base_actions, objective)

    def _scenario_quality_issues(
        self,
        actions: List[str],
        website_analysis: Dict[str, Any],
        objective: str,
    ) -> List[str]:
        """Flag scenario actions that are contradicted by observed website evidence."""
        issues: List[str] = []
        observed_ui = self._observed_ui_evidence(website_analysis)
        capabilities = self._observed_form_capabilities(website_analysis)
        objective_normalized = self._normalize_phrase(objective)
        observed_labels = {
            self._normalize_phrase(control["label"])
            for control in self._extract_observed_controls(website_analysis)
        }
        observed_labels.update(
            self._normalize_phrase(label)
            for label in (website_analysis.get("required_field_labels") or [])
            if str(label).strip()
        )
        if capabilities.get("has_form_name"):
            observed_labels.add(self._normalize_phrase("Form Name *"))
        if capabilities.get("has_description"):
            observed_labels.add(self._normalize_phrase("Description"))
        if capabilities.get("has_form_type"):
            observed_labels.add(self._normalize_phrase("Form Type *"))
        if capabilities.get("has_application_type"):
            observed_labels.add(self._normalize_phrase("Application Type *"))
        profile = self._objective_profile(objective)
        normalized_actions = [self._normalize_phrase(action) for action in actions if str(action).strip()]

        for idx, action in enumerate(actions, 1):
            text = self._normalize_phrase(action)
            if not text:
                continue

            quoted_labels = re.findall(r"['\"]([^'\"]{2,60})['\"]", action)
            for label in quoted_labels:
                if self._normalize_phrase(label) not in observed_labels:
                    issues.append(f"Step {idx} refers to unobserved label '{label}'.")

            if "draft" in text and not capabilities["has_draft"]:
                issues.append(f"Step {idx} refers to Draft even though Draft was not observed.")
            if "status" in text and not capabilities["has_status"]:
                issues.append(f"Step {idx} treats an unobserved status field as part of the workflow.")
            if "project" in text and "project" not in objective_normalized and not (
                capabilities["has_projects"] and any(term in observed_ui for term in ["linked", "link", "assign project", "project type"])
            ):
                issues.append(f"Step {idx} introduces project-linking behavior not supported by the observed flow.")
            if "save" in text and "save" not in observed_ui and "publish" in observed_ui:
                issues.append(f"Step {idx} requires Save even though only a publish-style action was observed.")
            if "swipe" in text and "swipe" not in observed_ui:
                issues.append(f"Step {idx} requires swipe gestures that were not observed.")
            if "reorder" in text and "reorder" not in observed_ui:
                issues.append(f"Step {idx} requires reordering behavior that was not observed.")
            if "preview" in text and "preview" not in observed_ui:
                issues.append(f"Step {idx} requires Preview, which was not observed.")
            if "dropdown" in text and "dropdown" not in observed_ui and "form type" not in text:
                issues.append(f"Step {idx} requires a Dropdown option that was not observed.")
            if "form builder" in text and capabilities["has_create_form"] and "/forms/new" in observed_ui:
                issues.append(f"Step {idx} depends on Form Builder navigation even though direct form creation was observed.")
            if "sidebar" in text and "sidebar" not in observed_ui:
                issues.append(f"Step {idx} assumes a sidebar-specific interaction not evidenced in the crawl.")
            if "top navigation" in text and "top navigation" not in observed_ui:
                issues.append(f"Step {idx} assumes a top navigation pattern not evidenced in the crawl.")
            if "drag" in text and not any(token in observed_ui for token in ["drag", "drop", "component"]):
                issues.append(f"Step {idx} requires drag-and-drop behavior not evidenced in the crawl.")
            if "project tag" in text and "project tag" not in observed_ui and "project tags" not in observed_ui:
                issues.append(f"Step {idx} requires a project-tag control that was not observed.")
            if "project filter" in text and "project filter" not in observed_ui and "project filters" not in observed_ui:
                issues.append(f"Step {idx} requires project filters that were not observed.")
            if "project type" in text and "project type" not in observed_ui:
                issues.append(f"Step {idx} requires a project-type field that was not observed.")
            if "new form" in text and "new form" not in observed_ui and "create form" in observed_ui:
                issues.append(f"Step {idx} uses New Form even though the observed creation action used a different visible label.")
            if "relevant option" in text:
                issues.append(f"Step {idx} still contains a placeholder action instead of an observed control.")
            if "relevant navigation path" in text:
                issues.append(f"Step {idx} still contains a placeholder navigation step instead of an observed control.")
            if "strongest visible next action" in text:
                issues.append(f"Step {idx} is too vague to execute reliably from observed controls.")
            if "next visible step in the current workflow" in text:
                issues.append(f"Step {idx} is too generic and should be replaced by an observed control or field.")
            if "dropdown" in text and "form type" not in text and "dropdown" not in observed_ui:
                issues.append(f"Step {idx} depends on an unspecified dropdown that was not observed.")
            if "active" in text and "active" not in observed_ui:
                issues.append(f"Step {idx} expects an Active state that was not observed.")
            if "drag" in text and "drag" not in observed_ui and "drop" not in observed_ui:
                issues.append(f"Step {idx} requires drag-and-drop behavior that was not observed.")

        if profile["kind"] == "create":
            commit_idx = next(
                (
                    idx for idx, text in enumerate(normalized_actions, 1)
                    if any(token in text for token in ("save", "publish", "submit", "confirm"))
                ),
                None,
            )
            for idx, text in enumerate(normalized_actions, 1):
                if any(token in text for token in ("verify", "confirmation", "directory", "list", "searchable")):
                    if commit_idx is None or idx < commit_idx:
                        issues.append(
                            f"Step {idx} verifies the created result before a visible save/publish/submit action."
                        )
                        break

            for label in capabilities.get("required_field_labels", [])[:4]:
                normalized_label = self._normalize_phrase(label)
                if normalized_label and not any(normalized_label in text for text in normalized_actions):
                    issues.append(
                        f"The scenario does not explicitly handle observed required field '{label}'."
                    )

            if capabilities.get("component_labels"):
                builder_idx = next(
                    (
                        idx for idx, text in enumerate(normalized_actions, 1)
                        if any(token in text for token in ("text input", "paragraph input", "form step", "form section", "field", "component", "builder"))
                    ),
                    None,
                )
                if builder_idx is None:
                    issues.append(
                        "The scenario does not add visible builder content even though builder controls were observed."
                    )
                elif commit_idx is not None and builder_idx > commit_idx:
                    issues.append(
                        "The scenario tries to save/publish before adding the visible builder content."
                    )

        return issues

    def _build_evidence_based_actions(
        self,
        website_analysis: Dict[str, Any],
        objective: str,
        persona: Dict[str, Any],
    ) -> List[str]:
        """Build a scenario from observed capabilities when the generated one is not achievable."""
        website_url = persona.get("website_url", "") or website_analysis.get("url", "")
        objective_profile = self._objective_profile(objective)
        capabilities = self._observed_form_capabilities(website_analysis)
        candidates = self._objective_control_candidates(website_analysis, objective)

        def control_phrase(control: Dict[str, str], fallback: str) -> str:
            label = control.get("label", "").strip()
            return f"the visible {label} {control.get('kind', 'control')}".strip() if label else fallback

        if objective_profile["kind"] == "create" and capabilities["has_forms_workflow"]:
            actions: List[str] = [
                f"Open {website_url or 'the website'} and complete authentication if it is required.",
                "Open the forms workflow using the visible navigation.",
            ]
            if candidates["start"]:
                actions.append(f"Use {control_phrase(candidates['start'][0], 'the visible creation action')} to start a new form.")
            elif capabilities["has_create_form"]:
                actions.append('Use the visible "Create Form" action to start a new form.')
            else:
                actions.append("Reach the visible creation workflow for a new form.")

            explicit_required_labels = self._sorted_required_field_labels(
                capabilities.get("required_field_labels", [])
            )
            added_field_action = False
            if explicit_required_labels:
                for label in explicit_required_labels[:4]:
                    actions.append(self._field_action_from_label(label))
                    added_field_action = True

                if len(explicit_required_labels) >= 2:
                    actions.append(
                        "If completing one required field reveals another required field, complete that newly visible required field before continuing."
                    )
            else:
                if capabilities["has_form_name"]:
                    actions.append('Enter the required information in the "Form Name *" field.')
                    added_field_action = True
                if capabilities["has_description"]:
                    actions.append('Enter the required information in the "Description" field.')
                    added_field_action = True
                if capabilities["has_form_type"]:
                    if capabilities.get("form_type_options"):
                        options = '" or "'.join(capabilities["form_type_options"][:2])
                        actions.append(f'Choose a visible option such as "{options}" in the "Form Type *" field.')
                    else:
                        actions.append('Choose a visible option in the "Form Type *" field.')
                    added_field_action = True
                if capabilities.get("has_application_type"):
                    actions.append('If "Application Type *" appears after selecting the form type, choose one visible option in that field before continuing.')

                remaining_field_candidates = []
                for field in candidates["fields"][:4]:
                    label = " ".join(str(field["label"]).split()).strip()
                    lowered = label.lower()
                    if any(token in lowered for token in ("form name", "description", "form type", "application type")):
                        continue
                    remaining_field_candidates.append(field)
                for field in remaining_field_candidates[:2]:
                    label = field["label"].lower()
                    if "type" in label:
                        actions.append(f"Choose one of the visible options in {control_phrase(field, 'the required field')} if it is required.")
                    else:
                        actions.append(f"Enter meaningful information in {control_phrase(field, 'the required field')} if it is required.")
                    added_field_action = True

                if capabilities["has_form_type"]:
                    actions.append(
                        "If completing the form type reveals another required field, complete that newly visible required field before continuing."
                    )

            added_builder_action = False
            if candidates["builder"]:
                actions.append(f"Use {control_phrase(candidates['builder'][0], 'the available builder control')} to add visible form content.")
                added_builder_action = True
            elif capabilities["component_labels"]:
                actions.append("Add at least one visible field or section using the available builder controls.")
                added_builder_action = True

            if not added_field_action:
                actions.append("Complete the visible required fields before trying to finish the form.")
            if not added_builder_action and any(token in self._observed_ui_evidence(website_analysis) for token in ["form step", "form section", "text input", "paragraph input"]):
                actions.append("Add a visible field or section if the builder requires content before finishing.")

            if candidates["commit"]:
                actions.append(f"Use {control_phrase(candidates['commit'][0], 'the visible final action')} when the required information is ready.")
            elif capabilities["has_publish_form"]:
                actions.append("Click 'Publish Form' when the visible required information is ready.")
            elif capabilities["has_save_form"]:
                actions.append("Use the visible save action when the required information is ready.")
            if any("search all columns" in self._normalize_phrase(control["label"]) for control in self._extract_observed_controls(website_analysis)):
                actions.append("Return to the forms list if needed and search for the created form using the visible search field.")
            actions.append("Verify that a visible confirmation, saved state, or created-form result appears.")
            return self._adapt_actions_to_persona_behavior(
                list(dict.fromkeys(actions))[:self.MAX_SCENARIO_STEPS],
                persona,
                objective,
            )[:self.MAX_SCENARIO_STEPS]

        return self._default_key_actions(website_analysis, website_url, objective)

    def _build_evidence_based_success_criteria(
        self,
        website_analysis: Dict[str, Any],
        objective: str,
    ) -> List[str]:
        """Build success criteria that match the observed site capabilities."""
        profile = self._objective_profile(objective)
        capabilities = self._observed_form_capabilities(website_analysis)

        if profile["kind"] == "create" and capabilities["has_forms_workflow"]:
            criteria = []
            if capabilities["has_create_form"]:
                criteria.append("A new-form workflow becomes visible.")
            if capabilities["has_form_name"] or capabilities["has_form_type"]:
                criteria.append("Required form details can be entered or selected in visible fields.")
            if capabilities["has_publish_form"]:
                criteria.append("The visible publish action can be reached after completing the required form details.")
            else:
                criteria.append("A visible save, submit, or confirmation action can be reached after completing the required form details.")
            criteria.append("A visible saved, published, or created-form state appears.")
            return list(dict.fromkeys(criteria))[:4]

        return profile["success_defaults"][:4]

    def save_scenario(self, scenario: Dict[str, Any], output_path: str) -> None:
        """Save scenario to a JSON file."""
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(scenario, f, indent=2, ensure_ascii=False)

        print(f"✅ Scenario saved: {output_path}")
