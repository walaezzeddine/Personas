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
from .workflow_context import build_workflow_context, select_relevant_pages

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
        provider: str = None,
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
        self.provider = provider or os.getenv("LLM_PROVIDER", "openai")
        self.temperature = temperature
        self.llm = self._init_llm(self.provider, model)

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

        workflow_context = website_analysis.get("workflow_context")
        if isinstance(workflow_context, dict) and str(workflow_context.get("llm_context") or "").strip():
            return str(workflow_context.get("llm_context")).strip()[:max_chars]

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

    def _workflow_context(
        self,
        website_analysis: Dict[str, Any],
        objective: str = "",
        parsed_gherkin: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return a compact objective-specific workflow slice, building one lazily if needed."""
        existing = website_analysis.get("workflow_context")
        if isinstance(existing, dict) and existing.get("grounding_terms"):
            return existing
        relevant_pages = select_relevant_pages(
            website_analysis,
            objective=objective,
            gherkin_summary=parsed_gherkin or website_analysis.get("gherkin_summary") or {},
        )
        built = build_workflow_context(
            relevant_pages,
            objective=objective,
            gherkin_summary=parsed_gherkin or website_analysis.get("gherkin_summary") or {},
            website_analysis=website_analysis,
        )
        if built:
            website_analysis["workflow_context"] = built
        return built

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
    def _blank_gherkin_summary() -> Dict[str, Any]:
        return {
            "feature": "",
            "scenario": "",
            "given": [],
            "when": [],
            "then": [],
        }

    @classmethod
    def _extract_gherkin_suite(cls, gherkin_text: str) -> Dict[str, Any]:
        """Extract a feature plus one or more scenario blocks from raw Gherkin text."""
        suite: Dict[str, Any] = {"feature": "", "scenarios": []}
        if not gherkin_text:
            return suite

        current_bucket = ""
        current = cls._blank_gherkin_summary()

        def flush_current() -> None:
            if current.get("scenario") or current.get("given") or current.get("when") or current.get("then"):
                suite["scenarios"].append(
                    {
                        "feature": suite.get("feature", ""),
                        "scenario": current.get("scenario", ""),
                        "given": list(current.get("given", [])),
                        "when": list(current.get("when", [])),
                        "then": list(current.get("then", [])),
                    }
                )

        for raw_line in str(gherkin_text).splitlines():
            line = " ".join(raw_line.split()).strip()
            if not line:
                continue

            lower = line.lower()
            if lower.startswith("feature:"):
                suite["feature"] = line.split(":", 1)[1].strip()
                continue
            if lower.startswith("scenario:"):
                flush_current()
                current = cls._blank_gherkin_summary()
                current["feature"] = suite.get("feature", "")
                current["scenario"] = line.split(":", 1)[1].strip()
                current_bucket = ""
                continue
            if lower.startswith("given "):
                current_bucket = "given"
                current[current_bucket].append(line[6:].strip())
                continue
            if lower.startswith("when "):
                current_bucket = "when"
                current[current_bucket].append(line[5:].strip())
                continue
            if lower.startswith("then "):
                current_bucket = "then"
                current[current_bucket].append(line[5:].strip())
                continue
            if lower.startswith("and "):
                if current_bucket in current:
                    current[current_bucket].append(line[4:].strip())
                continue

        flush_current()
        return suite

    @classmethod
    def _extract_gherkin_steps(cls, gherkin_text: str) -> Dict[str, Any]:
        """Backward-compatible single-scenario summary from raw Gherkin text."""
        suite = cls._extract_gherkin_suite(gherkin_text)
        scenarios = suite.get("scenarios") or []
        if scenarios:
            summary = dict(scenarios[0])
            summary["feature"] = suite.get("feature", summary.get("feature", ""))
            return summary

        summary = cls._blank_gherkin_summary()
        summary["feature"] = suite.get("feature", "")
        return summary

    @classmethod
    def _select_relevant_gherkin_summary(
        cls,
        gherkin_text: str,
        objective: str = "",
    ) -> Dict[str, Any]:
        """Pick the Gherkin scenario that best matches the current task objective."""
        suite = cls._extract_gherkin_suite(gherkin_text)
        scenarios = suite.get("scenarios") or []
        if not scenarios:
            summary = cls._blank_gherkin_summary()
            summary["feature"] = suite.get("feature", "")
            return summary
        if len(scenarios) == 1:
            summary = dict(scenarios[0])
            summary["feature"] = suite.get("feature", summary.get("feature", ""))
            return summary

        objective_tokens = cls._phrase_keywords(objective)
        best_summary = scenarios[0]
        best_score = -1
        for summary in scenarios:
            haystack_parts = [
                summary.get("scenario", ""),
                " ".join(summary.get("given", [])),
                " ".join(summary.get("when", [])),
                " ".join(summary.get("then", [])),
            ]
            haystack = " ".join(part for part in haystack_parts if part).lower()
            score = 0
            for token in objective_tokens:
                if token and token in haystack:
                    score += 3
            scenario_title = str(summary.get("scenario") or "").lower()
            if objective and objective.lower() in scenario_title:
                score += 5
            if score > best_score:
                best_score = score
                best_summary = summary

        selected = dict(best_summary)
        selected["feature"] = suite.get("feature", selected.get("feature", ""))
        return selected

    @classmethod
    def _build_gherkin_guidance(cls, gherkin_text: str, objective: str = "") -> str:
        """Convert raw Gherkin into compact scenario guidance for prompt injection."""
        parsed = cls._select_relevant_gherkin_summary(gherkin_text, objective=objective)
        if not any(parsed.values()):
            return ""

        lines: List[str] = []
        if parsed.get("feature"):
            lines.append(f"Feature: {parsed['feature']}")
        if parsed.get("scenario"):
            lines.append(f"Scenario: {parsed['scenario']}")
        if parsed.get("given"):
            lines.append("Preconditions:")
            lines.extend(f"- {item}" for item in parsed["given"][:5])
        if parsed.get("when"):
            lines.append("Required business actions:")
            lines.extend(f"- {item}" for item in parsed["when"][:7])
        if parsed.get("then"):
            lines.append("Expected business outcomes:")
            lines.extend(f"- {item}" for item in parsed["then"][:5])

        lines.append(
            "Use this as business intent only — guide the step content and order from it, "
            "but write every key_action in plain English. Never use Given/When/Then keywords in the steps."
        )
        return "\n".join(lines)

    @staticmethod
    def _derive_gherkin_objective(parsed_gherkin: Dict[str, Any]) -> str:
        """Use the Gherkin scenario title as the canonical objective when available."""
        scenario_title = " ".join(str(parsed_gherkin.get("scenario") or "").split()).strip()
        if scenario_title:
            return scenario_title
        when_steps = parsed_gherkin.get("when") or []
        if when_steps:
            first_step = " ".join(str(when_steps[0]).split()).strip()
            return first_step[:120]
        return ""

    @staticmethod
    def _humanize_gherkin_fragment(text: str) -> str:
        """Clean a Gherkin fragment without changing its core business meaning."""
        normalized = " ".join(str(text or "").split()).strip().rstrip(".")
        if not normalized:
            return ""
        normalized = re.sub(r"^I\s+", "", normalized, flags=re.IGNORECASE)
        return normalized

    @classmethod
    def _gherkin_action_to_key_action(cls, action: str) -> str:
        """Turn one Gherkin WHEN fragment into an executable plain-English step."""
        text = cls._humanize_gherkin_fragment(action)
        if not text:
            return ""

        lowered = text.lower()
        quoted = re.findall(r'"([^"]+)"', text)

        if quoted and any(token in lowered for token in ("click on", "click the", "click ")):
            label = quoted[0]
            if any(token in lowered for token in ("navigation", "sidebar", "menu")):
                return f'Open the "{label}" section from the visible navigation.'
            if any(token in label.lower() for token in ("create", "new", "add", "+")):
                return f'Use the "{label}" action to start the requested creation flow.'
            if any(token in label.lower() for token in ("save", "submit", "publish", "confirm")):
                return f'Use the "{label}" action when the required details are ready.'
            return f'Use the "{label}" control.'

        if any(token in lowered for token in ("complete ", "fill ", "enter ")):
            if "including" in lowered:
                return text[0].upper() + text[1:] + "."
            return f"Complete {text}."

        if any(token in lowered for token in ("link ", "associate ", "assign ")):
            return text[0].upper() + text[1:] + "."

        if any(token in lowered for token in ("select ", "choose ")):
            return text[0].upper() + text[1:] + "."

        return text[0].upper() + text[1:] + "."

    @classmethod
    def _gherkin_outcome_to_success_criterion(cls, outcome: str) -> str:
        """Turn one Gherkin THEN fragment into a verifiable success criterion."""
        text = cls._humanize_gherkin_fragment(outcome)
        if not text:
            return ""
        lowered = text.lower()
        if lowered.startswith(("the ", "a ", "an ")):
            return text[0].upper() + text[1:] + "."
        return f"Verify that {text}."

    @classmethod
    def _build_key_actions_from_gherkin(
        cls,
        parsed_gherkin: Dict[str, Any],
        persona: Dict[str, Any],
        website_url: str = "",
    ) -> List[str]:
        """
        Build the ordered scenario backbone from Gherkin.

        Preconditions are setup context; only WHEN steps define the business actions.
        This avoids treating a GIVEN like "a funding round exists" as an instruction
        to create a funding round.
        """
        actions: List[str] = []
        given_items = [str(item).strip() for item in (parsed_gherkin.get("given") or []) if str(item).strip()]
        when_items = [str(item).strip() for item in (parsed_gherkin.get("when") or []) if str(item).strip()]

        login_context = " ".join(given_items).lower()
        if "logged in" in login_context or "log in" in login_context or "authenticated" in login_context:
            admin_role = ""
            role_match = re.search(r"logged in as (?:a |an |the )?(.+?)(?: administrator)?$", login_context)
            if role_match:
                admin_role = role_match.group(1).strip()
            role_suffix = f" as {admin_role}" if admin_role else ""
            actions.append(f"Open {website_url or 'the website'} and complete authentication{role_suffix} if required.")
        else:
            actions.append(f"Open {website_url or 'the website'} and reach the starting state for the scenario.")

        for item in when_items:
            step = cls._gherkin_action_to_key_action(item)
            if step:
                actions.append(step)

        return list(dict.fromkeys(actions))[:cls.MAX_SCENARIO_STEPS]

    @classmethod
    def _build_success_criteria_from_gherkin(cls, parsed_gherkin: Dict[str, Any]) -> List[str]:
        criteria = [
            cls._gherkin_outcome_to_success_criterion(item)
            for item in (parsed_gherkin.get("then") or [])
        ]
        return list(dict.fromkeys(criterion for criterion in criteria if criterion))[:cls.MAX_SUCCESS_CRITERIA]

    def _scenario_needs_gherkin_repair(
        self,
        scenario: Dict[str, Any],
        parsed_gherkin: Dict[str, Any],
    ) -> bool:
        """Detect when generated actions drift away from the selected Gherkin story."""
        actions_text = " ".join(str(action or "") for action in (scenario.get("key_actions") or [])).lower()
        if not actions_text:
            return True

        gherkin_text = " ".join(
            [str(parsed_gherkin.get("scenario") or "")]
            + [str(item or "") for item in (parsed_gherkin.get("when") or [])]
            + [str(item or "") for item in (parsed_gherkin.get("then") or [])]
        ).lower()
        gherkin_tokens = set(self._phrase_keywords(gherkin_text))
        action_tokens = set(self._phrase_keywords(actions_text))

        # If the story is project-centered, unrelated form/funding-round creation
        # language is a strong drift signal.
        if "project" in gherkin_tokens:
            wrong_flow_markers = (
                "forms workflow",
                "create funding round",
                "save funding round",
                "created form",
                "form builder",
            )
            if any(marker in actions_text for marker in wrong_flow_markers):
                return True
            if "project" not in action_tokens and "projects" not in action_tokens:
                return True

        required_phrases = [
            self._humanize_gherkin_fragment(item)
            for item in (parsed_gherkin.get("when") or [])
            if self._humanize_gherkin_fragment(item)
        ]
        for phrase in required_phrases:
            keywords = [token for token in self._phrase_keywords(phrase) if token not in {"visible", "required"}]
            if not keywords:
                continue
            # Require at least one meaningful keyword per Gherkin action. This is
            # intentionally light so persona wording can vary.
            if not any(keyword in action_tokens for keyword in keywords):
                return True

        return False

    @staticmethod
    def _response_content_to_text(content: Any) -> str:
        """Normalize provider-specific message content into plain text."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    value = item.get("text") or item.get("content") or item.get("value")
                    if value:
                        parts.append(str(value))
                elif item is not None:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(content or "")

    @classmethod
    def _extract_json_object(cls, response_content: Any) -> Dict[str, Any]:
        """Extract a JSON object from LLM output, including fenced or lightly truncated JSON."""
        text = cls._response_content_to_text(response_content).strip()
        if not text:
            raise json.JSONDecodeError("Empty LLM response", "", 0)

        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()

        decoder = json.JSONDecoder()
        for candidate in (text, text[text.find("{"):] if "{" in text else ""):
            candidate = candidate.strip()
            if not candidate:
                continue
            try:
                obj, _ = decoder.raw_decode(candidate)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

        start = text.find("{")
        if start < 0:
            raise json.JSONDecodeError("No JSON object found in LLM response", text, 0)

        stack: List[str] = []
        in_string = False
        escaped = False
        last_balanced_end = -1

        for idx, char in enumerate(text[start:], start=start):
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char in "{[":
                stack.append("}" if char == "{" else "]")
            elif char in "}]":
                if stack and stack[-1] == char:
                    stack.pop()
                    if not stack:
                        last_balanced_end = idx + 1
                        break

        candidates: List[str] = []
        if last_balanced_end > start:
            candidates.append(text[start:last_balanced_end])

        repaired = text[start:].strip()
        if in_string:
            repaired += '"'
        repaired = re.sub(r",\s*$", "", repaired)
        repaired += "".join(reversed(stack))
        candidates.append(repaired)

        for candidate in candidates:
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

        raise json.JSONDecodeError("Could not parse JSON object from LLM response", text, start)

    def _adapt_gherkin_actions_to_persona(
        self,
        canonical_actions: List[str],
        canonical_success: List[str],
        persona: Dict[str, Any],
    ) -> List[str]:
        """Preserve the Gherkin flow while making fallback/repair actions persona-specific."""
        actions = [str(action).strip() for action in canonical_actions if str(action).strip()]
        if not actions:
            actions = list(persona.get("actions_site") or [])

        vitesse = str(persona.get("vitesse_navigation", "moyenne") or "moyenne").lower()
        style = str(persona.get("style_navigation", "normal") or "normal").lower()
        tolerance = str(persona.get("tolerance_erreurs", "haute") or "haute").lower()
        try:
            patience = int(float(persona.get("patience_attente_sec", 8) or 8))
        except (TypeError, ValueError):
            patience = 8

        is_fast = vitesse == "rapide" or "direct" in style or "impulsif" in style or patience <= 5
        is_careful = (
            vitesse in {"lente", "lent"}
            or "verification" in style
            or "vérification" in style
            or "prudent" in style
            or tolerance in {"faible", "low"}
            or patience >= 12
        )

        if is_fast:
            adapted: List[str] = []
            for action in actions:
                lowered = action.lower()
                if "authentication" in lowered or "log in" in lowered:
                    adapted.append(action)
                elif "section" in lowered or "navigation" in lowered:
                    adapted.append(f"Go directly through the visible navigation: {action}")
                elif any(token in lowered for token in ("create", "start")):
                    adapted.append(f"Use the first clear creation action without extra exploration: {action}")
                elif any(token in lowered for token in ("complete", "fill", "enter", "link", "associate")):
                    adapted.append(f"Complete only the required details and required links: {action}")
                elif any(token in lowered for token in ("save", "submit")):
                    adapted.append(f"Save as soon as the required fields are complete: {action}")
                else:
                    adapted.append(action)
            if canonical_success:
                adapted.append(f"Do one final visible confirmation: {canonical_success[0]}")
            return list(dict.fromkeys(adapted))[:7]

        if is_careful:
            adapted = []
            for action in actions:
                lowered = action.lower()
                adapted.append(action)
                if "authentication" in lowered or "starting state" in lowered:
                    adapted.append("Check that the correct role and starting workspace are visible before continuing.")
                elif "section" in lowered or "navigation" in lowered:
                    adapted.append("Verify that the expected workspace is open before starting the creation flow.")
                elif any(token in lowered for token in ("complete", "fill", "enter", "link", "associate")):
                    adapted.append("Review the entered details and linked reference before moving to the next action.")
                elif any(token in lowered for token in ("save", "submit")):
                    adapted.append("Before leaving the flow, inspect the saved result against the expected business outcome.")
            adapted.extend(canonical_success[:2])
            return list(dict.fromkeys(adapted))[:12]

        adapted = list(actions)
        if canonical_success:
            adapted.append(f"Verify the result once before finishing: {canonical_success[0]}")
        return list(dict.fromkeys(adapted))[:9]

    def _build_persona_gherkin_fallback_scenario(
        self,
        persona: Dict[str, Any],
        objective: str,
        scenario_title: str,
        canonical_actions: List[str],
        canonical_success: List[str],
    ) -> Dict[str, Any]:
        """Build a non-generic fallback from Gherkin plus persona behavior."""
        persona_name = persona.get("nom", "Persona")
        vitesse = str(persona.get("vitesse_navigation", "moyenne") or "moyenne").lower()
        style = str(persona.get("style_navigation", "normal") or "normal").lower()
        behavior_label = "direct" if vitesse == "rapide" or "direct" in style else "verification-first" if "verification" in style or vitesse in {"lente", "lent"} else "balanced"
        return {
            "name": f"{persona_name} {behavior_label} scenario",
            "objectif": objective,
            "description": (
                f"{persona_name} follows the Gherkin business flow with a {behavior_label} operating style."
            ),
            "key_actions": self._adapt_gherkin_actions_to_persona(
                canonical_actions,
                canonical_success,
                persona,
            ),
            "success_criteria": canonical_success or self._objective_profile(objective)["success_defaults"],
            "strict_done_validation": True,
        }

    @staticmethod
    def _phrase_keywords(*phrases: str) -> List[str]:
        """Extract stable content keywords for lightweight observed-label matching."""
        stopwords = {
            "the", "and", "for", "with", "from", "that", "this", "into", "over",
            "your", "their", "then", "when", "using", "visible", "relevant",
            "site", "website", "page", "workflow", "state", "area", "path",
            "icon", "column", "list", "current", "action", "actions",
            "account", "exists", "created",
            "open", "click", "select", "search", "confirm",
            "une", "des", "les", "pour", "avec", "dans", "sur", "ces",
            "a", "an", "to", "of", "in", "on",
        }
        tokens: List[str] = []
        for phrase in phrases:
            for token in re.findall(r"[a-z0-9]+", str(phrase or "").lower()):
                if len(token) > 2 and token not in stopwords and token not in tokens:
                    tokens.append(token)
        return tokens

    def _observed_text_candidates(self, website_analysis: Dict[str, Any]) -> List[str]:
        """Collect human-readable observed labels and phrases for exact grounding."""
        candidates: List[str] = []
        seen = set()

        def add(value: str) -> None:
            normalized = " ".join(str(value or "").split()).strip()
            lowered = normalized.lower()
            if (
                not normalized
                or lowered in seen
                or lowered.startswith("http://")
                or lowered.startswith("https://")
                or lowered.startswith("/")
                or re.fullmatch(r"[a-z]+://.+", lowered)
            ):
                return
            seen.add(lowered)
            candidates.append(normalized)

        for control in self._extract_observed_controls(website_analysis):
            add(control.get("label", ""))

        required_field_labels = website_analysis.get("required_field_labels") or []
        if isinstance(required_field_labels, list):
            for label in required_field_labels:
                add(label)

        for key in ("key_features", "user_actions", "forms_and_inputs", "user_pain_points"):
            values = website_analysis.get(key) or []
            if isinstance(values, list):
                for value in values:
                    add(value)

        pages = self._task_flow_pages(website_analysis)
        if isinstance(pages, list):
            for page in pages[:12]:
                if not isinstance(page, dict):
                    continue
                for key in ("title", "url"):
                    add(page.get(key, ""))
                task_fields = page.get("task_fields") or []
                if isinstance(task_fields, list):
                    for field in task_fields:
                        add(field)

        return candidates

    @staticmethod
    def _is_ambiguous_short_label(value: str) -> bool:
        normalized = " ".join(str(value or "").split()).strip()
        if not normalized:
            return True
        if len(normalized) <= 2 and " " not in normalized:
            return True
        if re.fullmatch(r"[a-zA-Z]", normalized):
            return True
        return False

    def _objective_focus_keywords(self, objective: str) -> set[str]:
        # Base set of generic domain-noun anchors; site-specific terms (e.g. "applicant")
        # are intentionally omitted — they would only match for one specific portal.
        base_anchors = {
            "project", "projects",
            "funding", "round", "rounds",
            "user", "users",
            "document", "documents", "upload",
            "form", "forms",
        }
        objective_tokens = set(self._phrase_keywords(objective))
        # Any noun from the objective that isn't a stop-word counts as a focus keyword.
        focus = {token for token in objective_tokens if token in base_anchors or len(token) > 4}
        return focus

    def _candidate_conflicts_with_objective(
        self,
        candidate_keywords: List[str],
        requested_keywords: List[str],
        objective: str = "",
    ) -> bool:
        """Reject unrelated workflow labels when the requested action is generic."""
        generic_action_tokens = {"save", "create", "new", "add", "confirm", "continue", "submit", "upload"}
        requested_set = set(requested_keywords)
        candidate_set = set(candidate_keywords)
        objective_focus = self._objective_focus_keywords(objective)

        if not requested_set or not candidate_set:
            return False
        if not requested_set.issubset(generic_action_tokens):
            return False
        if not objective_focus:
            return False

        candidate_focus = candidate_set & {
            "project", "projects",
            "funding", "round", "rounds",
            "user", "users",
            "document", "documents", "upload",
            "form", "forms",
        }
        if candidate_focus and not (candidate_focus & objective_focus):
            return True
        return False

    def _find_observed_phrase(
        self,
        website_analysis: Dict[str, Any],
        phrases: List[str],
        kinds: Optional[List[str]] = None,
        objective: str = "",
    ) -> str:
        """Return the best observed label/phrase match for the requested business concept."""
        requested = [self._humanize_gherkin_fragment(phrase) for phrase in phrases if self._humanize_gherkin_fragment(phrase)]
        if not requested:
            return ""

        requested_norm = [self._normalize_phrase(phrase) for phrase in requested]
        requested_keywords = self._phrase_keywords(*requested)

        candidate_texts: List[str] = []
        if kinds:
            allowed = {kind.lower() for kind in kinds}
            for control in self._extract_observed_controls(website_analysis):
                if str(control.get("kind") or "").lower() in allowed:
                    candidate_texts.append(str(control.get("label") or ""))
        else:
            candidate_texts = list(self._observed_text_candidates(website_analysis))

        best_score = -1
        best_match = ""
        for candidate in candidate_texts:
            normalized = " ".join(str(candidate or "").split()).strip()
            candidate_norm = self._normalize_phrase(normalized)
            if not candidate_norm:
                continue
            if self._is_ambiguous_short_label(normalized):
                continue
            if (
                candidate_norm.startswith("http://")
                or candidate_norm.startswith("https://")
                or candidate_norm.startswith("/")
                or "://" in candidate_norm
            ):
                continue

            score = 0
            if any(candidate_norm == phrase for phrase in requested_norm):
                score = 100
            elif any(phrase and phrase in candidate_norm for phrase in requested_norm):
                score = 92
            elif any(candidate_norm and candidate_norm in phrase for phrase in requested_norm):
                if len(candidate_norm) >= 3:
                    score = 88
            else:
                candidate_keywords = self._phrase_keywords(normalized)
                if self._candidate_conflicts_with_objective(candidate_keywords, requested_keywords, objective=objective):
                    continue
                overlap = len(set(requested_keywords) & set(candidate_keywords))
                if overlap >= 2:
                    score = 60 + (overlap * 8)
                elif overlap == 1 and len(requested_keywords) <= 2 and len(candidate_keywords) <= 4:
                    score = 52
                elif any(token in candidate_norm for token in requested_keywords):
                    score = 45

            if score > best_score or (score == best_score and best_match and len(normalized) < len(best_match)):
                best_score = score
                best_match = normalized

        return best_match if best_score >= 45 else ""

    def _gherkin_relevance_keywords(
        self,
        parsed_gherkin: Dict[str, Any],
        objective: str = "",
    ) -> List[str]:
        """Extract compact relevance keywords from the Gherkin story and objective."""
        phrases: List[str] = [objective]
        for key in ("scenario", "feature"):
            phrases.append(str(parsed_gherkin.get(key) or ""))
        for bucket in ("given", "when", "then"):
            phrases.extend(str(item or "") for item in (parsed_gherkin.get(bucket) or []))

        keywords = self._phrase_keywords(*phrases)
        # Priority tokens are derived from the objective/gherkin itself, so any domain-specific
        # term that actually appears in the objective will naturally surface here.
        # We keep only generic structural tokens as the priority anchor set.
        priority_anchor = {
            "project", "projects", "user", "users", "assign", "assigned", "assignment",
            "actions", "search", "confirm", "forms", "form", "document", "documents",
        }
        # Also promote any objective-domain noun that appears in the keyword list
        objective_tokens = set(self._phrase_keywords(objective))
        priority = [
            token for token in keywords
            if token in priority_anchor or token in objective_tokens
        ]
        remainder = [token for token in keywords if token not in set(priority)]
        return (priority + remainder)[:16]

    def _score_page_relevance(self, page: Dict[str, Any], keywords: List[str]) -> int:
        """Rank a crawled page against the current Gherkin objective."""
        if not isinstance(page, dict):
            return 0
        if not keywords:
            return 0

        url = str(page.get("url") or "").lower()
        title = str(page.get("title") or "").lower()
        role = str(page.get("page_role") or "").lower()
        task_fields = " ".join(str(value or "") for value in (page.get("task_fields") or [])).lower()
        page_keywords = " ".join(str(value or "") for value in (page.get("page_keywords") or [])).lower()
        table_text = json.dumps(page.get("observed_tables") or [], ensure_ascii=False).lower()
        dialog_text = json.dumps(page.get("observed_dialogs") or [], ensure_ascii=False).lower()
        verification_text = " ".join(str(value or "") for value in (page.get("observed_verification_targets") or [])).lower()
        combined = " ".join([url, title, task_fields, page_keywords, table_text, dialog_text, verification_text])

        score = 0
        for keyword in keywords:
            if keyword in url:
                score += 5
            if keyword in title:
                score += 4
            if keyword in page_keywords:
                score += 4
            if keyword in task_fields:
                score += 3
            if keyword in table_text or keyword in dialog_text or keyword in verification_text:
                score += 4
            elif keyword in combined:
                score += 1

        if role == "assignment" and any(token in keywords for token in ("assign", "assignment", "assigned")):
            score += 6
        if role == "verification" and any(token in keywords for token in ("assigned", "confirm", "project", "user")):
            score += 4
        if role == "list" and any(token in keywords for token in ("project", "projects", "user", "users")):
            score += 3
        if role == "auth":
            score += 1

        return score

    def _select_relevant_pages(
        self,
        website_analysis: Dict[str, Any],
        keywords: List[str],
        max_pages: int = 4,
    ) -> List[Dict[str, Any]]:
        """Select a compact, high-signal subset of crawled pages for the current story."""
        pseudo_gherkin = {"when": keywords}
        return select_relevant_pages(
            website_analysis,
            objective=" ".join(keywords[:8]),
            gherkin_summary=pseudo_gherkin,
            max_pages=max_pages,
        )

    def _build_gherkin_guided_scenario(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
        parsed_gherkin: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Generate a persona-specific scenario with LLM using Gherkin as the structural skeleton.

        The LLM decides all step content, count, phrasing, and verification level based on
        the persona's behavioral profile. No hardcoded step templates.
        """
        objective = persona.get("objectif", "Complete the task")
        persona_name = persona.get("nom", "Unknown")
        website_url = persona.get("website_url", "") or website_analysis.get("url", "")

        vitesse = str(persona.get("vitesse_navigation", "moyenne") or "moyenne").strip().lower()
        style = str(persona.get("style_navigation", "normal") or "normal").strip().lower()
        tolerance = str(persona.get("tolerance_erreurs", "haute") or "haute").strip().lower()
        try:
            patience = int(float(persona.get("patience_attente_sec", 8) or 8))
        except (TypeError, ValueError):
            patience = 8

        is_fast = vitesse == "rapide"
        is_slow = vitesse in ("lente", "lent")
        is_careful = "prudent" in style or tolerance in {"faible", "low"}
        is_impulsive = "impulsif" in style or "impulsive" in style

        if is_fast or is_impulsive:
            step_count_guidance = "5-7 steps total (fewer, direct)"
            verification_guidance = "skip optional verifications; proceed to the goal without extra checks"
            phrasing_guidance = "direct, confident, fast phrasing — use words like 'immediately', 'directly', 'quickly'"
            persona_behavior_note = (
                "This persona takes the most direct path possible. "
                "They skip review steps, skip comparisons, and submit as soon as the form is filled."
            )
        elif is_slow or is_careful:
            step_count_guidance = "9-12 steps total (thorough, deliberate)"
            verification_guidance = (
                "add an explicit 'check' or 'review' step after each major state change "
                "(after navigation, after form fill, after selection, before final submit)"
            )
            phrasing_guidance = "careful, methodical phrasing — use 'carefully review', 'verify that', 'check before proceeding'"
            persona_behavior_note = (
                "This persona verifies their work at each stage. "
                "They never rush. They confirm each step before moving to the next."
            )
        else:
            step_count_guidance = "7-9 steps total"
            verification_guidance = "verify once before the final commit action"
            phrasing_guidance = "balanced, practical phrasing"
            persona_behavior_note = "This persona follows a standard, balanced workflow."

        given_items = parsed_gherkin.get("given") or []
        when_items = parsed_gherkin.get("when") or []
        then_items = parsed_gherkin.get("then") or []
        scenario_title = parsed_gherkin.get("scenario") or ""
        feature_title = parsed_gherkin.get("feature") or ""
        canonical_actions = self._build_key_actions_from_gherkin(parsed_gherkin, persona, website_url)
        canonical_success = self._build_success_criteria_from_gherkin(parsed_gherkin)

        gherkin_lines = []
        if feature_title:
            gherkin_lines.append(f"Feature: {feature_title}")
        if scenario_title:
            gherkin_lines.append(f"Scenario: {scenario_title}")
        if given_items:
            gherkin_lines.append("GIVEN (preconditions — starting state before the test):")
            gherkin_lines.extend(f"  - {g}" for g in given_items)
        if when_items:
            gherkin_lines.append("WHEN (business actions — what the user does):")
            gherkin_lines.extend(f"  - {w}" for w in when_items)
        if then_items:
            gherkin_lines.append("THEN (expected outcomes — what must be visible after):")
            gherkin_lines.extend(f"  - {t}" for t in then_items)
        gherkin_skeleton = "\n".join(gherkin_lines) if gherkin_lines else "(No Gherkin provided — derive from objective and UI evidence)"
        canonical_actions_text = "\n".join(f"{idx}. {action}" for idx, action in enumerate(canonical_actions, 1))
        canonical_success_text = "\n".join(f"- {criterion}" for criterion in canonical_success)

        ui_context = self._build_llm_context(website_analysis)
        controls_catalog = self._observed_controls_catalog(website_analysis)
        evidence_brief = self._objective_site_brief(website_analysis, objective)

        prompt = f"""You are a QA test scenario designer. Generate a test scenario for the persona "{persona_name}".

## GHERKIN BUSINESS SKELETON
This defines the BUSINESS INTENT and STRUCTURE the scenario must follow:
{gherkin_skeleton}

## REQUIRED ACTION BACKBONE
Use these actions as the ordered backbone. You may adjust tone for the persona, but do not change the business object or replace it with a different workflow:
{canonical_actions_text or "- No canonical action backbone could be derived."}

## REQUIRED ACCEPTANCE CHECKS
The success criteria must preserve these expected outcomes:
{canonical_success_text or "- Use observable outcomes from the Gherkin THEN steps."}

## PERSONA BEHAVIORAL PROFILE
- Name: {persona_name}
- Objective: {objective}
- Navigation speed: {vitesse} → {"fast, wants to reach goal as quickly as possible" if is_fast else "slow, takes time at each step" if is_slow else "moderate pace"}
- Navigation style: {style} → {"impulsive, skips verifications, takes the shortest path" if is_impulsive else "cautious, checks and verifies everything" if is_careful else "balanced and practical"}
- Error tolerance: {tolerance}
- Patience: {patience}s → {"low patience" if patience <= 4 else "high patience" if patience >= 12 else "moderate patience"}

Behavioral summary: {persona_behavior_note}

## BEHAVIORAL REQUIREMENTS (must shape EVERY step)
- Total step count: {step_count_guidance}
- Verification style: {verification_guidance}
- Action phrasing: {phrasing_guidance}

## WEBSITE CONTEXT
URL: {website_url or "(not specified)"}
{ui_context}

## OBSERVED UI EVIDENCE FOR THIS OBJECTIVE
{evidence_brief}

## OBSERVED CONTROLS (only use labels that appear here — never invent UI labels)
{controls_catalog}

## STRUCTURE REQUIREMENT
Generate key_actions as a FLAT LIST of plain English action steps. Internally the list should flow:
  - 1-2 setup steps (authenticate, navigate to the starting point)
  - N core action steps (implement the Gherkin WHEN steps, deeply adapted to {persona_name}'s behavioral style)
  - 1-2 verification steps at the end (confirm the expected outcome is visible)

CRITICAL: Do NOT use "Given", "When", "Then", or any Gherkin keywords in the step text.
Write every step as a plain English instruction a real user would follow.
CRITICAL: A GIVEN precondition is not a user action. If the Gherkin says a funding round already exists, do not create a funding round; link to the existing active funding round when the WHEN step asks for it.
CRITICAL: If the Gherkin says "Projects" or "+ Create Project", keep the scenario in the Projects workflow. Do not replace it with Forms, Create Funding Round, Form Builder, or any adjacent workflow.
CRITICAL: Preserve quoted Gherkin UI labels such as "Projects", "+ Create Project", and "Save" as business-required labels, even if the observed crawl evidence is incomplete.
CRITICAL: Do not use filters/search unless the Gherkin explicitly asks the user to filter or search. A Funding Round in a project-creation flow is a form/reference field to select, NOT a table filter.
CRITICAL: Do not include "wait for state to settle", "wait patiently", or similar wait-only steps as business actions. Waiting can be implied inside a navigation/save step, not listed as a standalone scenario step.
CRITICAL: Do not verify a project "status" unless the Gherkin THEN step asks for status OR the observed controls/evidence explicitly show a status field for this workflow. Otherwise verify creation/list/detail evidence.
CRITICAL: Use the visible final action from the business flow/evidence, such as "Save" or "Save Project". Do not rename it to "submit for review" unless that exact concept is observed.

IMPORTANT: The scenario for {persona_name} must be BEHAVIORALLY DISTINCT from a scenario generated for a persona with opposite behavior:
- {"A fast persona: fewer steps, no optional checks, direct language, submit as soon as possible." if is_fast or is_impulsive else "A careful persona: more steps, explicit verify/review steps at each stage, deliberate language, confirms before each major action." if is_careful or is_slow else "A balanced persona: standard flow with one verification before final submission."}

Return ONLY valid JSON — no markdown, no prose, no code fences:
{{
  "name": "Scenario name that reflects {persona_name}'s behavioral style (not just the objective)",
  "objectif": "{objective}",
  "description": "One sentence describing specifically how {persona_name} approaches this task",
  "key_actions": [
    "Log in with the provided credentials",
    "Navigate to the relevant section using the visible navigation",
    "Fill in the required fields with meaningful information",
    "Submit or save the form using the visible action button",
    "Verify that the expected outcome is visible on screen"
  ],
  "success_criteria": [
    "Observable outcome derived from the THEN steps — a verifiable assertion about what is visible"
  ],
  "strict_done_validation": true
}}"""

        try:
            messages = [
                SystemMessage(content=(
                    "You are a QA scenario designer. Generate behaviorally distinct test scenarios "
                    "for specific personas. Use the Gherkin only as a reference for business intent — "
                    "write all steps in plain English, never using Given/When/Then keywords. "
                    "Return ONLY valid JSON. Never invent UI labels not found in the observed controls."
                )),
                HumanMessage(content=prompt),
            ]
            response = self.llm.invoke(messages)
            response_text = self._response_content_to_text(response.content)
            scenario = self._extract_json_object(response_text)

            if self._scenario_needs_gherkin_repair(scenario, parsed_gherkin):
                print("Repairing Gherkin-guided scenario to preserve required business flow")
                scenario["key_actions"] = self._adapt_gherkin_actions_to_persona(
                    canonical_actions,
                    canonical_success,
                    persona,
                )
                if canonical_success:
                    scenario["success_criteria"] = canonical_success

            print(f"✅ Gherkin-guided scenario generated for {persona_name}: {scenario.get('name', 'Unnamed')}")
            return self._validate_scenario(scenario, persona, website_analysis)

        except Exception as e:
            print(f"Gherkin-guided LLM generation failed ({e}); using persona-adapted Gherkin fallback")
            scenario = self._build_persona_gherkin_fallback_scenario(
                persona=persona,
                objective=objective,
                scenario_title=scenario_title,
                canonical_actions=canonical_actions or self._default_key_actions(website_analysis, website_url, objective),
                canonical_success=canonical_success,
            )
            return self._validate_scenario(scenario, persona, website_analysis)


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
        workflow_context = self._workflow_context(website_analysis, objective=objective)
        if isinstance(workflow_context, dict):
            relevant = []
            relevant.extend(str(line).strip() for line in (workflow_context.get("evidence_lines") or []) if str(line).strip())
            relevant.extend(str(line).strip() for line in (workflow_context.get("primary_actions") or []) if str(line).strip())
            relevant.extend(str(line).strip() for line in (workflow_context.get("required_fields") or []) if str(line).strip())
            relevant.extend(str(line).strip() for line in (workflow_context.get("verification_targets") or []) if str(line).strip())
            if relevant:
                deduped = []
                seen = set()
                for item in relevant:
                    lowered = item.lower()
                    if lowered in seen:
                        continue
                    seen.add(lowered)
                    deduped.append(item)
                return "\n".join(f"- {item}" for item in deduped[:10])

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
        workflow_context = website_analysis.get("workflow_context")
        if isinstance(workflow_context, dict):
            lines: List[str] = []
            seen = set()

            def add_workflow_line(prefix: str, label: str) -> None:
                normalized = " ".join(str(label).split())
                if not normalized:
                    return
                line = f"- {prefix}: {normalized}"
                lowered = line.lower()
                if lowered not in seen:
                    seen.add(lowered)
                    lines.append(line)

            for label in workflow_context.get("navigation_labels") or []:
                add_workflow_line("navigation", label)
            for label in workflow_context.get("primary_actions") or []:
                add_workflow_line("action", label)
            for label in workflow_context.get("dialog_fields") or []:
                add_workflow_line("field", label)
            for label in workflow_context.get("verification_targets") or []:
                add_workflow_line("verification", label)

            if lines:
                return "\n".join(lines[:max_lines])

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
            "has_save_project": has("save project"),
            "has_create_project": has("create project"),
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

    def _sorted_required_field_labels(self, labels: List[str]) -> List[str]:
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
                "source": "user_actions",
                "actions_are_required": True,
                "persona_behavior": behavior_profile,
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
                "source": "user_actions",
                "actions_are_required": True,
                "persona_behavior": behavior_profile,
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
        return self._generate_internal(persona, website_analysis)

    def generate_with_gherkin_guidance(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
        gherkin_text: str,
        bypass_evidence_first: bool = True,
    ) -> Dict[str, Any]:
        """
        Experiment-only generation path that injects Gherkin business intent
        while keeping crawler evidence as the UI source of truth.

        This does not affect the existing generation flow unless called explicitly.
        """
        current_objective = str(persona.get("objectif") or "")
        parsed_gherkin = self._select_relevant_gherkin_summary(gherkin_text, objective=current_objective)
        gherkin_guidance = self._build_gherkin_guidance(gherkin_text, objective=current_objective)
        persona_for_guided = dict(persona)
        gherkin_objective = self._derive_gherkin_objective(parsed_gherkin)
        if gherkin_objective and not current_objective:
            persona_for_guided["objectif"] = gherkin_objective
        if parsed_gherkin.get("when"):
            return self._build_gherkin_guided_scenario(
                persona_for_guided,
                website_analysis,
                parsed_gherkin,
            )
        return self._generate_internal(
            persona_for_guided,
            website_analysis,
            gherkin_guidance=gherkin_guidance,
            bypass_evidence_first=bypass_evidence_first,
            experiment_label=" [gherkin-guided]",
        )

    def _generate_internal(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
        gherkin_guidance: str = "",
        bypass_evidence_first: bool = False,
        experiment_label: str = "",
    ) -> Dict[str, Any]:
        """Shared scenario generation flow with optional Gherkin guidance."""
        print(f"\n📝 Generating scenario for persona: {persona.get('nom', 'Unknown')}{experiment_label}...")

        # Extract key persona attributes
        objectif = persona.get("objectif", "Complete the task")
        objective_profile = self._objective_profile(objectif)

        # Check if user has already edited and saved actions
        user_edited_actions = persona.get("actions_site", [])
        if (
            self._actions_are_user_curated(persona)
            and user_edited_actions
            and isinstance(user_edited_actions, list)
            and len(user_edited_actions) > 0
            and not gherkin_guidance
        ):
            print(f"✅ Using user-edited actions ({len(user_edited_actions)} actions)")
            return self._build_scenario_with_user_actions(persona, user_edited_actions, website_analysis)

        force_controls_grounding = (
            False if bypass_evidence_first else
            self._should_prefer_evidence_first_scenario(persona, website_analysis)
        )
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

        gherkin_section = ""
        if gherkin_guidance.strip():
            gherkin_section = f"""

## GHERKIN BUSINESS STORY
{gherkin_guidance}
"""

        # Derive explicit behavioral parameters for the LLM
        vitesse = str(persona.get("vitesse_navigation", "moyenne") or "moyenne").strip().lower()
        style = str(persona.get("style_navigation", "normal") or "normal").strip().lower()
        tolerance = str(persona.get("tolerance_erreurs", "haute") or "haute").strip().lower()
        try:
            patience_sec = int(float(persona.get("patience_attente_sec", 8) or 8))
        except (TypeError, ValueError):
            patience_sec = 8

        is_fast = vitesse == "rapide"
        is_slow = vitesse in ("lente", "lent")
        is_careful = "prudent" in style or tolerance in {"faible", "low"}
        is_impulsive = "impulsif" in style or "impulsive" in style

        if is_fast or is_impulsive:
            step_count_guidance = "5-7 steps total"
            verification_guidance = "skip optional verifications; proceed directly to the goal"
            phrasing_guidance = "direct, fast, confident — use 'immediately', 'directly', 'quickly'"
            behavioral_note = "Takes the shortest path. Never adds extra checks. Submits as soon as fields are filled."
        elif is_slow or is_careful:
            step_count_guidance = "9-12 steps total"
            verification_guidance = (
                "add an explicit 'Check...' or 'Verify...' step after each major state change "
                "(after navigation, after form fill, after selection, before final submit)"
            )
            phrasing_guidance = "careful, deliberate — use 'carefully review', 'verify that', 'check before proceeding'"
            behavioral_note = "Verifies at each stage. Never rushes. Confirms each action before moving on."
        else:
            step_count_guidance = "7-9 steps total"
            verification_guidance = "verify once before the final commit action"
            phrasing_guidance = "balanced and practical"
            behavioral_note = "Follows a standard, efficient workflow with one final verification."

        prompt = f"""You are a QA test scenario designer. Generate a test scenario for persona "{persona.get('nom', 'Unknown')}".

## PERSONA BEHAVIORAL PROFILE
{persona_context}

Behavioral summary: {behavioral_note}

## BEHAVIORAL REQUIREMENTS (shape EVERY step around these)
- Total steps: {step_count_guidance}
- Verification style: {verification_guidance}
- Phrasing style: {phrasing_guidance}

## WEBSITE CONTEXT
{llm_context}

## OBSERVED SITE EVIDENCE FOR THIS OBJECTIVE
{evidence_brief}

## OBSERVED CONTROLS (only use labels found here — never invent labels)
{controls_catalog}

## OBSERVED REQUIRED FIELD LABELS
{required_fields_catalog}
{gherkin_section}

## STRUCTURE REQUIREMENT
Generate key_actions as a flat list of plain English steps. Internally the list should flow:

  Setup (1-2 steps):       Authenticate and navigate to the starting point
  Core actions (N steps):  Business actions deeply adapted to the persona's behavioral style.
                           {"Fast/impulsive: merge actions, skip verifications, use direct language." if is_fast or is_impulsive else "Careful/slow: add explicit check/verify/review steps at each stage, use deliberate language." if is_careful or is_slow else "Balanced: standard flow with no unnecessary extra steps."}
  Verification (1-2 steps): At least one step must confirm the expected outcome is visible

CRITICAL: Do NOT write "Given", "When", "Then", or any Gherkin keyword inside a step.
Write every step as a plain English instruction a real user would follow.
CRITICAL: Do not use filters/search unless the objective or Gherkin explicitly asks the user to filter or search. A referenced record such as Funding Round should be selected in the form/reference field when the user is creating a project.
CRITICAL: Do not include wait-only steps such as "wait for visible state to settle" as business actions. Waiting can be implied inside a navigation/save step.
CRITICAL: Do not verify "status" unless status is explicitly requested or clearly observed for this workflow. Otherwise verify the saved/created result.
CRITICAL: Use the visible final action label from evidence, such as "Save" or "Save Project"; do not rename it to "submit for review" unless that wording is observed.

The scenario for "{persona.get('nom', 'Unknown')}" must be BEHAVIORALLY DISTINCT from a scenario for a persona with opposite traits.

## ACTION INSPIRATION (reference only — do NOT copy verbatim)
{actions_inspiration}

## OUTPUT FORMAT
Return ONLY valid JSON — no markdown, no prose, no code fences:
{{
  "name": "Scenario name that reflects the persona's behavioral style, not just the objective",
  "objectif": "{objectif}",
  "description": "One sentence: how this specific persona approaches this task",
  "key_actions": [
    "Log in with the provided credentials",
    "Navigate to the relevant section using the visible navigation",
    "Fill in the required fields with meaningful information",
    "Submit or save using the visible action button",
    "Verify that the expected outcome is visible on screen"
  ],
  "success_criteria": [
    "Observable outcome 1 — a verifiable assertion about what is visible after completion",
    "Observable outcome 2"
  ],
  "strict_done_validation": {str(objective_profile['strict_done_validation']).lower()}
}}

## CONSTRAINTS
1. "objectif" MUST be exactly: "{objectif}" — do not rephrase.
2. Steps must be HIGH-LEVEL what-to-do. No selectors, no code, no XPath.
3. Only use labels from the observed controls catalog. Generic phrasing when a label is not found.
4. Objective guidance: {objective_profile['scenario_guidance']}
5. For creation objectives: include entering inputs AND verifying a visible post-submit outcome.
6. Do not invent record names, statuses, or workflow branches not shown in the evidence.
7. Do not turn reference fields into table filters unless filtering is explicitly part of the user request.
"""

        if force_controls_grounding:
            prompt += "\n7. The site exposes a concrete form workflow. Build steps from observed form controls rather than inventing a generic flow.\n"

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
            response_text = self._response_content_to_text(response.content)
            scenario = self._extract_json_object(response_text)

            # Validate and normalize the scenario
            scenario = self._validate_scenario(scenario, persona, website_analysis)

            print(f"✅ Scenario generated{experiment_label}: {scenario.get('name', 'Unnamed')}")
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

        # Log quality warnings as informational only — do NOT replace LLM-generated steps.
        # The LLM is the authoritative source for scenario content.
        issues = self._scenario_quality_issues(
            scenario["key_actions"],
            website_analysis,
            persona_objectif,
        )
        if issues:
            print("ℹ️  Scenario quality notes (informational — LLM output kept as-is):")
            for issue in issues[:6]:
                print(f"   - {issue}")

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

    def _sanitize_key_actions(
        self,
        actions: List[str],
        website_analysis: Dict[str, Any],
        website_url: str,
        objective: str = "",
    ) -> List[str]:
        cleaned: List[str] = []
        for action in actions:
            text = " ".join(str(action).split())
            if not text:
                continue
            text = re.sub(r"https?://\S+", website_url or "the website", text)
            text = re.sub(r"^\d+[.)]\s*", "", text)
            text = re.sub(r"\s+", " ", text).strip()
            text = self._normalize_generated_action_step(text, website_analysis, objective)
            if not text:
                continue
            if text and not text.endswith("."):
                text += "."
            cleaned.append(text)
        return list(dict.fromkeys(cleaned))

    def _normalize_generated_action_step(
        self,
        text: str,
        website_analysis: Dict[str, Any],
        objective: str = "",
    ) -> str:
        """Remove common LLM drift without changing the intended business flow."""
        normalized = self._normalize_phrase(text)
        objective_normalized = self._normalize_phrase(objective)
        observed_ui = self._observed_ui_evidence(website_analysis)
        capabilities = self._observed_form_capabilities(website_analysis)

        if re.search(r"\bwait\b.*\b(visible state|settle|strategy|progressing|workflow)\b", normalized):
            return ""

        if "funding round" in normalized and "filter" in normalized and "filter" not in objective_normalized:
            text = re.sub(r"\bfilters?\b", "field", text, flags=re.IGNORECASE)
            text = re.sub(r"\bfilter\b", "field", text, flags=re.IGNORECASE)
            text = re.sub(
                r"Carefully review the available fields?, including Project Type and Funding Round",
                "Carefully review the project creation fields, including the Funding Round field",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"Select the appropriate Funding Round field",
                "Select the appropriate Funding Round value in the project creation form",
                text,
                flags=re.IGNORECASE,
            )

        if "status" in normalized and not capabilities.get("has_status") and "status" not in objective_normalized and "status" not in observed_ui:
            text = re.sub(
                r"\b(?:project\s+)?status\b",
                "saved project result",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"\breflects?\s+the\s+expected\s+outcome\b",
                "is visible with the expected saved details",
                text,
                flags=re.IGNORECASE,
            )

        if (
            capabilities.get("has_save_project")
            and re.search(r"\b(submit|save)\b", normalized)
            and "create project" in normalized
        ):
            text = re.sub(
                r"\b(?:using|with|by clicking)\s+the\s+Create\s+Project\s+(?:action\s+)?button\b",
                "using the Save Project action button",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"\b(?:using|with|by clicking)\s+the\s+Create\s+Project\s+action\b",
                "using the Save Project action",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"\bSubmit\s+the\s+project\s+creation\b",
                "Save the project creation",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"\bSubmit\s+the\s+new\s+project\b",
                "Save the new project",
                text,
                flags=re.IGNORECASE,
            )

        text = re.sub(r"\bsubmit the project for review\b", "save the project", text, flags=re.IGNORECASE)
        text = re.sub(r"\bsubmit the project creation form\b", "save the project creation form", text, flags=re.IGNORECASE)
        return " ".join(text.split()).strip()

    def _adapt_actions_to_persona_behavior(
        self,
        actions: List[str],
        persona: Dict[str, Any],
        objective: str,
    ) -> List[str]:
        """Keep generated scenarios behaviorally distinct after sanitization."""
        deduped = list(dict.fromkeys(str(a).strip() for a in actions if str(a).strip()))
        if not deduped:
            return deduped

        profile = self._persona_behavior_profile(persona)
        lower_actions = " ".join(deduped).lower()

        def insert_before_commit(step: str) -> None:
            if step.lower() in lower_actions:
                return
            commit_idx = next(
                (
                    idx for idx, action in enumerate(deduped)
                    if any(token in action.lower() for token in ("save", "submit", "publish", "confirm"))
                ),
                len(deduped),
            )
            deduped.insert(max(1, commit_idx), step)

        if profile.get("careful"):
            insert_before_commit("Review the important visible values before using the final save or submit action.")
        elif profile.get("impulsive"):
            if "shortest visible path" not in lower_actions:
                deduped.insert(
                    min(2, len(deduped)),
                    "Use the shortest visible path and avoid optional review steps unless validation requires them.",
                )

        return list(dict.fromkeys(deduped))[:self.MAX_SCENARIO_STEPS]

    def _default_key_actions(self, website_analysis: Dict[str, Any], website_url: str, objective: str = "") -> List[str]:
        feature = ""
        features = website_analysis.get("key_features") or []
        if isinstance(features, list) and features:
            feature = str(features[0]).strip()
        feature_suffix = f" related to {feature}" if feature else ""
        return [
            f"Open {website_url or 'the website'} and identify the main path toward the goal.",
            f"Use the navigation or visible workflow area{feature_suffix}.",
            "Complete the primary task flow using the visible interface.",
            "Confirm that the expected result appears in the current workflow state.",
        ]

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
            if (
                "save" in text
                and "save" not in observed_ui
                and not capabilities.get("has_save_project")
                and not capabilities.get("has_save_form")
                and "publish" in observed_ui
            ):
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
            if commit_idx is None:
                issues.append("Scenario is missing a visible save/publish/submit action.")
            else:
                # Only flag clearly post-completion tokens appearing before the commit step.
                # "verify" alone is valid pre-save validation and should not be flagged.
                post_completion_tokens = ("directory", "list", "searchable", "confirmation page", "success message")
                for idx, text in enumerate(normalized_actions, 1):
                    if idx < commit_idx and any(token in text for token in post_completion_tokens):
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
