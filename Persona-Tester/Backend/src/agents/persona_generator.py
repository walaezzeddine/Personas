"""
Persona Generator - LLM 2
Generates realistic personas based on website analysis.

Input: Website description (from WebsiteAnalyzer)
Output: Multiple personas with tailored behaviors (JSON)
"""

import os
import json
import uuid
import time
import re
import hashlib
import random
import unicodedata
from typing import Dict, Any, List, Tuple
from copy import deepcopy
from pathlib import Path
from dotenv import load_dotenv
from ..tools.workflow_context import build_workflow_context, select_relevant_pages

# Load environment variables
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from ..observability import (
    langfuse_flush,
    langfuse_observation,
    langfuse_trace_attributes,
    record_generation_usage,
    score_current_run,
    start_run_span,
)


class PersonaGenerator:
    """
    LLM-powered persona generator that:
    1. Takes website analysis
    2. Generates multiple personas with different behavioral profiles
    3. Tailors behaviors to the website's specific features and user segments
    """

    _REPEATED_DEFAULT_NAME_SETS = (
        {"ethan", "liam"},
    )

    def __init__(self, provider: str = "openai", model: str = None, temperature: float = 0.8):
        """
        Initialize the Persona Generator with an LLM.

        Args:
            provider: LLM provider ('ollama', 'openai', 'github', 'google', 'groq')
            model: Model name (defaults based on provider)
            temperature: LLM temperature for creativity
        """
        self.provider = provider
        self.temperature = temperature
        self.llm = self._init_llm(provider, model)

    @staticmethod
    def _response_content_to_text(content: Any) -> str:
        """Normalize provider-specific message content into text for JSON parsing."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("content") or ""
                    if text:
                        parts.append(str(text))
                elif item is not None:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(content or "")

    @staticmethod
    def _preview_llm_text(text: str, limit: int = 500) -> str:
        compact = " ".join(str(text or "").split())
        if len(compact) > limit:
            return compact[:limit] + "..."
        return compact

    @staticmethod
    def _allow_deterministic_persona_fallback() -> bool:
        """Keep local fallback personas opt-in so normal generation remains LLM-authored."""
        return os.getenv("ALLOW_DETERMINISTIC_PERSONA_FALLBACK", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    def _init_llm(self, provider: str, model: str = None) -> ChatOpenAI:
        """Initialize LLM based on provider."""
        if provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            default_model = os.getenv("OLLAMA_MODEL", "qwen2")  # qwen2/mistral/neural-chat are free
            return ChatOpenAI(
                model=model or default_model,
                base_url=base_url,
                api_key="ollama",
                temperature=self.temperature,
                max_tokens=5000,
            )
        if provider == "google":
            google_key = os.getenv("GOOGLE_API_KEY")
            if not google_key:
                raise ValueError("GOOGLE_API_KEY not set in .env")
            return ChatGoogleGenerativeAI(
                model=model or "gemini-1.5-flash",
                google_api_key=google_key,
                temperature=self.temperature,
                max_output_tokens=5000,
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
                max_tokens=5000,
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
                max_tokens=5000,
            )
        else:  # openai (default)
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set in .env")
            base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or "https://api.openai.com/v1"
            return ChatOpenAI(
                model=model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                base_url=base_url,
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=5000,
            )

    def _format_site_context(self, website_analysis: Dict[str, Any]) -> str:
        """
        Build the SITE CONTEXT section of the persona prompt from the analyzer output.
        Prefers the analyzer's `llm_context` markdown brief; falls back to a compact
        summary built from structured fields.
        """
        if not website_analysis:
            return "## SITE CONTEXT\n(No site analysis available â€” generate generic personas.)"

        domain = website_analysis.get("domain") or website_analysis.get("url", "website")
        llm_ctx = website_analysis.get("llm_context")
        gherkin_block = self._format_gherkin_context(website_analysis)
        workflow_context = self._workflow_context(website_analysis)
        workflow_block = ""
        if workflow_context:
            workflow_lines = [str(line).strip() for line in str(workflow_context.get("llm_context") or "").splitlines() if str(line).strip()]
            if workflow_lines:
                workflow_block = "## RELEVANT WORKFLOW CONTEXT\n" + "\n".join(workflow_lines[:8])
        if isinstance(llm_ctx, str) and llm_ctx.strip():
            # Cap to keep the overall prompt reasonable.
            context = f"## SITE CONTEXT â€” {domain}\n{llm_ctx.strip()[:3000]}"
            if workflow_block:
                context = f"{workflow_block}\n\n{context}"
            if gherkin_block:
                context = f"{context}\n\n{gherkin_block}"
            return context

        # Fallback: compose from structured fields
        parts = [f"## SITE CONTEXT â€” {domain}"]
        site_type = website_analysis.get("site_type") or website_analysis.get("type")
        if site_type:
            parts.append(f"- **Site type:** {site_type}")
        if website_analysis.get("primary_purpose"):
            parts.append(f"- **Primary purpose:** {website_analysis['primary_purpose']}")
        if website_analysis.get("industry"):
            parts.append(f"- **Industry:** {website_analysis['industry']}")

        feats = website_analysis.get("key_features") or []
        if feats:
            parts.append("- **Key features:**")
            for f in feats[:8]:
                parts.append(f"  - {f}")

        actions = website_analysis.get("user_actions") or []
        if actions:
            parts.append("- **User actions observed:** " + ", ".join(str(a) for a in actions[:10]))

        segments = website_analysis.get("target_audience") or []
        if segments:
            parts.append("- **User segments:**")
            for s in segments[:4]:
                if isinstance(s, dict):
                    name = s.get("segment", "user")
                    chars = s.get("characteristics", "")
                    mot = s.get("motivation", "")
                    parts.append(f"  - **{name}** â€” {chars}. Motivation: {mot}")
                else:
                    parts.append(f"  - {s}")

        journey = website_analysis.get("user_journey") or {}
        if isinstance(journey, dict) and journey.get("key_steps"):
            parts.append("- **Typical journey:** " + " â†’ ".join(str(s) for s in journey["key_steps"][:6]))

        forms = website_analysis.get("forms_and_inputs") or []
        if forms:
            parts.append("- **Forms & inputs:** " + "; ".join(str(f) for f in forms[:6]))

        pains = website_analysis.get("user_pain_points") or []
        if pains:
            parts.append("- **Known pain points:** " + "; ".join(str(p) for p in pains[:5]))

        if workflow_block:
            parts.append(workflow_block)

        if gherkin_block:
            parts.append(gherkin_block)

        return "\n".join(parts)

    @staticmethod
    def _format_gherkin_context(website_analysis: Dict[str, Any]) -> str:
        """Add a compact business-flow anchor when Gherkin guidance is available."""
        if not isinstance(website_analysis, dict):
            return ""

        guidance = str(website_analysis.get("gherkin_guidance") or "").strip()
        summary = website_analysis.get("gherkin_summary") or {}
        if not guidance and not isinstance(summary, dict):
            return ""

        lines = ["## GHERKIN BUSINESS FLOW"]
        if isinstance(summary, dict):
            scenario = " ".join(str(summary.get("scenario") or "").split()).strip()
            if scenario:
                lines.append(f"- **Scenario:** {scenario}")

            given = [str(item).strip() for item in (summary.get("given") or []) if str(item).strip()]
            when = [str(item).strip() for item in (summary.get("when") or []) if str(item).strip()]
            then = [str(item).strip() for item in (summary.get("then") or []) if str(item).strip()]

            if when:
                lines.append("- **Core actions:** " + "; ".join(when[:4]))
            if then:
                lines.append("- **Success outcomes:** " + "; ".join(then[:3]))
            if given:
                lines.append("- **Preconditions:** " + "; ".join(given[:2]))

        if guidance:
            compact = "\n".join(
                line.strip()
                for line in guidance.splitlines()[:8]
                if line.strip()
            )
            if compact:
                lines.append(compact)

        return "\n".join(lines) if len(lines) > 1 else ""

    def _workflow_context(
        self,
        website_analysis: Dict[str, Any],
        objective: str | None = None,
    ) -> Dict[str, Any]:
        """Return a compact workflow-specific slice, building one lazily if missing."""
        if not isinstance(website_analysis, dict):
            return {}
        existing = website_analysis.get("workflow_context")
        if isinstance(existing, dict) and existing.get("grounding_terms"):
            return existing

        gherkin_summary = website_analysis.get("gherkin_summary") or {}
        relevant_pages = select_relevant_pages(
            website_analysis,
            objective=self._normalize_objective_text(objective or website_analysis.get("objective") or ""),
            gherkin_summary=gherkin_summary,
        )
        built = build_workflow_context(
            relevant_pages,
            objective=self._normalize_objective_text(objective or website_analysis.get("objective") or ""),
            gherkin_summary=gherkin_summary,
            website_analysis=website_analysis,
        )
        if built:
            website_analysis["workflow_context"] = built
        return built

    def _workflow_grounding_terms(
        self,
        website_analysis: Dict[str, Any],
        objective: str | None = None,
        limit: int = 12,
    ) -> List[str]:
        workflow_context = self._workflow_context(website_analysis, objective)
        if not workflow_context:
            return []

        terms: List[str] = []
        primary_subject = str(workflow_context.get("primary_subject") or "").lower().strip()
        for bucket in (
            "table_names",
            "create_actions",
            "selection_actions",
            "commit_actions",
            "reference_fields",
            "navigation_labels",
            "primary_actions",
            "dialog_actions",
            "dialog_fields",
            "required_fields",
            "verification_targets",
            "grounding_terms",
        ):
            for value in workflow_context.get(bucket) or []:
                normalized = " ".join(str(value).strip().split()).lower()
                if normalized == "scheme manager":
                    continue
                if primary_subject == "project" and "funding round" in normalized and any(token in normalized for token in ("create", "save")):
                    continue
                if normalized and normalized not in terms:
                    if primary_subject and primary_subject in normalized:
                        terms.insert(len([term for term in terms if primary_subject in term]), normalized)
                    else:
                        terms.append(normalized)
                if len(terms) >= limit:
                    return terms
        return terms

    def _workflow_subject_label(
        self,
        website_analysis: Dict[str, Any],
        objective: str | None = None,
    ) -> str:
        """Infer the core business object for naming and behavior phrasing."""
        workflow_context = self._workflow_context(website_analysis, objective)
        keywords = [str(value).lower() for value in (workflow_context.get("keywords") or [])]
        objective_text = self._normalize_objective_text(objective).lower()
        combined = " ".join(keywords + [objective_text])
        if "funding" in combined and "round" in combined and "project" not in combined:
            return "funding round"
        if "project" in combined:
            return "project"
        if "document" in combined:
            return "document"
        if "user" in combined:
            return "user"
        if "form" in combined:
            return "form"
        return "workflow"

    def _format_demographic_constraints(self, demographics_config: Dict[str, Any] | None) -> str:
        """Format demographic constraints for the LLM prompt."""
        if not demographics_config or "demographics" not in demographics_config:
            return ""

        demographics = demographics_config.get("demographics", [])
        if not demographics:
            return ""

        constraints = "\n## Demographic Constraints\nDistribute personas according to these demographics:\n"
        for field in demographics:
            label = field.get("label", "Unknown")
            values = field.get("values", [])
            if values:
                constraints += f"- **{label}**: "
                constraints += ", ".join([f"{v.get('value', '')} (weight: {v.get('weight', 1)})" for v in values])
                constraints += "\n"

        return constraints

    @staticmethod
    def _normalize_objective_text(value: str | None) -> str:
        """Normalize objective strings before prompt injection and quality checks."""
        text = str(value or "")
        text = unicodedata.normalize("NFKC", text)
        text = " ".join(text.split())
        return text.strip()

    def _is_generic_objective(self, value: str | None) -> bool:
        """Reject vague objectives that do not describe a real task."""
        objective = self._normalize_objective_text(value).lower()
        if not objective:
            return True

        generic_phrases = {
            "use this website",
            "use the website",
            "use this site",
            "use the site",
            "browse the website",
            "browse this website",
            "browse the site",
            "browse this site",
            "explore the website",
            "explore this website",
            "explore the site",
            "complete the task",
            "complete the main task",
            "complete the website task",
            "interact with the website",
            "interact with the site",
            "test website navigation",
        }
        if objective in generic_phrases:
            return True

        objective_tokens = self._objective_content_tokens(objective)
        if len(objective_tokens) >= 2:
            return False

        generic_single_terms = {
            "browse",
            "explore",
            "use",
            "interact",
            "navigate",
            "test",
            "review",
            "check",
            "website",
            "site",
            "task",
            "flow",
        }
        return not objective_tokens or all(token in generic_single_terms for token in objective_tokens)

    @staticmethod
    def _objective_content_tokens(text: str) -> set[str]:
        """Tokenize objectives without stripping core action words like create/form/book."""
        normalized = unicodedata.normalize("NFKD", str(text or "")).lower()
        tokens = re.findall(r"[a-z0-9]+", normalized)
        stopwords = {
            "the", "and", "with", "that", "this", "from", "into", "their", "they", "them",
            "for", "your", "our", "you", "are", "not", "but", "then",
            "pour", "avec", "dans", "leur", "leurs", "des", "une", "les", "est", "sont",
            "sur", "chez", "aux", "ces", "cet", "cette", "dans", "par",
            "a", "an", "to", "of",
        }
        return {token for token in tokens if len(token) > 1 and token not in stopwords}

    def _infer_objective_from_site_analysis(self, website_analysis: Dict[str, Any]) -> str:
        """Infer a non-generic fallback objective from analyzed site context."""
        candidates: List[str] = []

        journey = website_analysis.get("user_journey") or {}
        if isinstance(journey, dict):
            candidates.extend(
                str(journey.get(key) or "")
                for key in ("conversion_goal", "entry_point")
            )

        candidates.extend(
            str(website_analysis.get(key) or "")
            for key in ("primary_purpose", "description")
        )

        user_actions = website_analysis.get("user_actions") or []
        if isinstance(user_actions, list) and user_actions:
            action_text = ", ".join(str(action).strip() for action in user_actions[:2] if str(action).strip())
            if action_text:
                candidates.append(f"Complete a realistic flow involving {action_text}")

        for candidate in candidates:
            normalized = self._normalize_objective_text(candidate)
            if normalized and not self._is_generic_objective(normalized):
                return normalized
        return ""

    def _ensure_persona_shape(
        self,
        persona: Dict[str, Any],
        shared_objective: str,
        website_analysis: Dict[str, Any],
        index: int,
        source: str,
    ) -> Dict[str, Any]:
        """Repair missing persona fields so downstream code receives a complete object."""
        repaired = deepcopy(persona) if isinstance(persona, dict) else {}

        persona_title_seed = str(repaired.get("persona_title") or repaired.get("persona_type") or "").strip()
        normalized_name = self._normalize_persona_name(str(repaired.get("nom") or ""))
        if not normalized_name or self._looks_like_persona_label(normalized_name, persona_title_seed):
            inferred_name = self._extract_candidate_person_name(repaired)
            if inferred_name:
                normalized_name = inferred_name
        if not normalized_name or self._looks_like_persona_label(normalized_name, persona_title_seed):
            repaired["nom"] = self._default_persona_name(
                index,
                website_analysis=website_analysis,
                shared_objective=shared_objective,
            )
        else:
            repaired["nom"] = normalized_name

        normalized_shared_objective = self._normalize_objective_text(shared_objective)
        repaired["objectif"] = normalized_shared_objective or repaired.get("objectif") or ""

        device = str(repaired.get("device") or "").strip().lower()
        if device not in {"mobile", "desktop"}:
            device = self._default_device_for_site(website_analysis, index)
        repaired["device"] = device

        profile = repaired.get("behavioral_profile") or {}
        if not isinstance(profile, dict):
            profile = {"summary": str(profile)}

        description = str(repaired.get("description") or "").strip()
        general_description = str(repaired.get("general_description") or "").strip()
        summary = str(profile.get("summary") or "").strip()

        if not general_description:
            if description:
                general_description = description
            elif summary:
                general_description = f"{repaired['nom']} is trying to {repaired['objectif']} and behaves like this: {summary}"
            else:
                general_description = f"{repaired['nom']} is trying to {repaired['objectif']} with a distinct browsing style."

        repaired["general_description"] = general_description
        repaired["description"] = description or general_description

        profile["summary"] = summary or repaired["description"]
        repaired["behavioral_profile"] = profile

        persona_title = str(repaired.get("persona_title") or "").strip()
        persona_type = str(repaired.get("persona_type") or "").strip()

        if not persona_title:
            persona_title = persona_type or profile["summary"].split(".", 1)[0].strip() or f"Persona {index}"
        if not persona_type:
            persona_type = persona_title

        repaired["persona_title"] = persona_title
        repaired["persona_type"] = persona_type

        repaired.setdefault("actions_site", [])
        repaired.setdefault("patterns_comportement", [])
        repaired.setdefault("exploration_fonctionnalites", [])
        repaired.setdefault("comportements_specifiques", [])
        motivation = str(repaired.get("motivation_principale") or "").strip()
        if not motivation or self._motivation_restates_objective(motivation, shared_objective):
            repaired["motivation_principale"] = self._default_human_motivation(
                repaired,
                website_analysis,
                shared_objective,
                index,
            )
        repaired.setdefault("douleurs", [])
        repaired.setdefault("actions_site_source", "generated")
        repaired["generation_source"] = source
        repaired["website_domain"] = website_analysis.get("domain")
        repaired["website_url"] = website_analysis.get("url")
        repaired["index"] = index
        repaired = self._sanitize_persona_content(repaired, website_analysis)
        return repaired

    @staticmethod
    def _extract_candidate_person_name(persona: Dict[str, Any]) -> str:
        """Infer a likely first name from LLM-written narrative fields."""
        candidate_fields: List[str] = [
            str(persona.get("description") or ""),
            str(persona.get("general_description") or ""),
            str((persona.get("behavioral_profile") or {}).get("summary") or ""),
            str((persona.get("behavioral_profile") or {}).get("decision_style") or ""),
        ]
        role_tokens = {
            "form", "project", "builder", "creator", "specialist", "manager",
            "operator", "planner", "admin", "reviewer", "finisher",
        }
        for field in candidate_fields:
            match = re.match(r"\s*([A-Z][a-z]{2,20})\b", field.strip())
            if not match:
                continue
            name = match.group(1).strip()
            if name.lower() in role_tokens:
                continue
            return name
        return ""

    def _default_persona_name(
        self,
        index: int,
        website_analysis: Dict[str, Any] | None = None,
        shared_objective: str | None = None,
    ) -> str:
        """Provide varied fallback first names when the model omits or misuses `nom`."""
        names = [
            "Amina", "Jonah", "Leila", "Nora", "Youssef", "Mila", "Samir", "Ines",
            "Karim", "Aya", "Tariq", "Salma", "Nadia", "Idris", "Lina", "Rayan",
            "Meryem", "Noah", "Sara", "Adam", "Sofia", "Omar", "Yara", "Zayd",
            "Mina", "Ilyas", "Dina", "Rayane", "Loubna", "Anis", "Maya", "Leo",
        ]
        domain = ""
        if isinstance(website_analysis, dict):
            domain = str(website_analysis.get("domain") or website_analysis.get("url") or "").strip().lower()
        objective = self._normalize_objective_text(shared_objective).lower()
        seed_text = f"{domain}|{objective}|{time.time_ns()}|{random.random()}|{max(1, index)}"
        seed = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest()[:8], 16)
        offset = seed % len(names)
        return names[(offset + max(1, index) - 1) % len(names)]

    def _replace_repeated_default_names(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
        shared_objective: str,
    ) -> List[Dict[str, Any]]:
        """Avoid provider-default name pairs while preserving LLM-authored behavior."""
        normalized_names = {
            str(persona.get("nom") or "").strip().lower()
            for persona in personas
            if isinstance(persona, dict)
        }
        if not any(default_set.issubset(normalized_names) for default_set in self._REPEATED_DEFAULT_NAME_SETS):
            return personas

        used: set[str] = set()
        updated_batch: List[Dict[str, Any]] = []
        for index, persona in enumerate(personas, 1):
            if not isinstance(persona, dict):
                updated_batch.append(persona)
                continue

            old_name = " ".join(str(persona.get("nom") or "").split()).strip()
            replacement = self._default_persona_name(index, website_analysis, shared_objective)
            while replacement.lower() in used or replacement.lower() in normalized_names:
                replacement = self._default_persona_name(index + len(used) + 1, website_analysis, shared_objective)
            used.add(replacement.lower())

            updated = deepcopy(persona)
            if old_name:
                updated = self._replace_persona_name_text(updated, old_name, replacement)
            updated["nom"] = replacement
            updated_batch.append(self._align_persona_name_references(updated))

        print("ℹ️ Replaced repeated provider-default persona names with varied first names.")
        return updated_batch

    @staticmethod
    def _replace_persona_name_text(value: Any, old_name: str, new_name: str) -> Any:
        if isinstance(value, dict):
            return {
                key: PersonaGenerator._replace_persona_name_text(item, old_name, new_name)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [PersonaGenerator._replace_persona_name_text(item, old_name, new_name) for item in value]
        if isinstance(value, str):
            return re.sub(rf"\b{re.escape(old_name)}\b", new_name, value)
        return value

    def _motivation_restates_objective(self, motivation: str, objective: str | None) -> bool:
        """Detect placeholder motivations that merely repeat the requested task."""
        value = self._normalize_objective_text(motivation).lower()
        objective_value = self._normalize_objective_text(objective).lower()
        if not value:
            return True

        generic_markers = (
            "successfully complete this objective",
            "complete this objective",
            "complete the objective",
            "complete the task",
            "finish this task",
            "pursuing the objective",
            "achieve the objective",
        )
        if any(marker in value for marker in generic_markers):
            return True
        if objective_value and objective_value in value and len(value.split()) <= len(objective_value.split()) + 8:
            return True
        return False

    def _default_human_motivation(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
        objective: str | None,
        index: int,
    ) -> str:
        """Create a non-script motivation when the LLM returns a placeholder."""
        subject = self._workflow_subject_label(website_analysis, objective).lower()
        workflow_context = self._workflow_context(website_analysis, objective)
        reference_fields = [
            str(value).strip()
            for value in (workflow_context.get("reference_fields") or [])
            if str(value).strip()
        ] if isinstance(workflow_context, dict) else []
        reference_hint = reference_fields[0] if reference_fields else "the required context"

        speed = str(persona.get("vitesse_navigation") or "").strip().lower()
        style = str(persona.get("style_navigation") or "").strip().lower()
        if "prudent" in style or speed in {"lente", "lent", "slow"}:
            return (
                f"Wants the {subject} setup to be accurate enough that reviewers do not send it back "
                f"because {reference_hint} or required details were missed."
            )
        if "impulsif" in style or speed in {"rapide", "fast"}:
            return (
                f"Needs to move the {subject} setup forward quickly while keeping the minimum required "
                f"context, especially {reference_hint}, intact."
            )
        return (
            f"Wants a clean {subject} handoff where the saved record is easy to recognise, check, "
            "and continue from later."
        )

    @staticmethod
    def _looks_like_persona_label(name: str, persona_title_seed: str = "") -> bool:
        """Detect when `nom` contains a role/title instead of a first name."""
        normalized = " ".join(str(name or "").strip().split())
        if not normalized:
            return True

        lowered = normalized.lower()
        title_lower = " ".join(str(persona_title_seed or "").strip().split()).lower()
        if title_lower and lowered == title_lower:
            return True

        role_tokens = {
            "builder", "creator", "coordinator", "manager", "operator", "planner",
            "admin", "administrator", "reviewer", "finisher", "verifier",
            "form", "project", "status", "speed", "rapid", "logic", "workflow",
            "publish", "ready",
        }
        tokens = re.findall(r"[a-z]+", lowered)
        if not tokens:
            return True
        if len(tokens) >= 2 and any(token in role_tokens for token in tokens):
            return True
        if len(tokens) >= 3:
            return True
        return False

    def _supported_devices_for_site(self, website_analysis: Dict[str, Any]) -> set[str]:
        """Infer whether the site plausibly supports desktop only or both desktop/mobile personas."""
        evidence_text = self._site_evidence_text(website_analysis)

        desktop_primary_markers = [
            "form builder",
            "form editor",
            "reporting",
            "dashboard",
            "admin",
            "administrator",
            "back office",
            "portal",
            "console",
            "compliance",
            "project management",
            "internal tool",
            "workspace",
        ]
        mobile_friendly_markers = [
            "mobile",
            "responsive",
            "touch",
            "consumer",
            "shop",
            "booking",
            "travel",
            "news",
            "browse products",
            "e-commerce",
            "social",
        ]

        if any(marker in evidence_text for marker in desktop_primary_markers):
            supported = {"desktop"}
        else:
            supported = {"desktop", "mobile"}

        if any(marker in evidence_text for marker in mobile_friendly_markers):
            supported.add("mobile")

        return supported or {"desktop"}

    def _should_expect_device_diversity(self, website_analysis: Dict[str, Any], persona_count: int) -> bool:
        """Only demand device diversity when the site context plausibly supports multiple device modes."""
        supported_devices = self._supported_devices_for_site(website_analysis)
        return persona_count >= 2 and len(supported_devices) > 1

    def _default_device_for_site(self, website_analysis: Dict[str, Any], index: int) -> str:
        """Choose a plausible default device without hardcoding per-site behavior."""
        supported_devices = sorted(self._supported_devices_for_site(website_analysis))
        if supported_devices == ["desktop"]:
            return "desktop"
        return supported_devices[(index - 1) % len(supported_devices)]

    def _rebalance_devices_if_supported(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Spread personas across plausible devices when the site supports more than one."""
        if not self._should_expect_device_diversity(website_analysis, len(personas)):
            return personas

        devices = sorted(self._supported_devices_for_site(website_analysis))
        if len(devices) < 2:
            return personas

        current = {str(persona.get("device") or "").strip().lower() for persona in personas}
        if len(current) > 1:
            return personas

        for idx, persona in enumerate(personas, 1):
            persona["device"] = devices[(idx - 1) % len(devices)]
        return personas

    def _grounding_control_phrases(
        self,
        website_analysis: Dict[str, Any],
        objective: str | None = None,
        limit: int = 8,
    ) -> List[str]:
        """Return concrete observed controls that can anchor persona behavior."""
        phrases: List[str] = []
        workflow_terms = self._workflow_grounding_terms(website_analysis, objective, limit=limit)
        for term in workflow_terms:
            compact = " ".join(self._humanized_control_cue(str(term)).strip().split()).lower()
            if compact and compact not in phrases:
                phrases.append(compact)
            if len(phrases) >= limit:
                return phrases
        for term in self._objective_relevant_terms(website_analysis, objective):
            compact = " ".join(self._humanized_control_cue(str(term)).strip().split()).lower()
            if not compact or compact in phrases:
                continue
            phrases.append(compact)
            if len(phrases) >= limit:
                break
        return phrases

    def _preferred_start_navigation_label(
        self,
        website_analysis: Dict[str, Any],
        objective: str | None = None,
    ) -> str:
        """Infer the first business navigation target from Gherkin/navigation evidence."""
        workflow_context = self._workflow_context(website_analysis, objective or website_analysis.get("test_objective"))
        if not isinstance(workflow_context, dict):
            return ""

        navigation_labels = [
            " ".join(str(value).split()).strip()
            for value in (workflow_context.get("navigation_labels") or [])
            if str(value).strip()
        ]
        gherkin_actions = [
            " ".join(str(value).split()).strip()
            for value in (workflow_context.get("gherkin_actions") or [])
            if str(value).strip()
        ]

        ignored_labels = {"save", "submit", "cancel", "close", "back"}
        for action in gherkin_actions:
            quoted_labels = re.findall(r'"([^"]+)"', action)
            for label in quoted_labels:
                compact = " ".join(label.split()).strip()
                if compact and compact.lower().strip("+ ") not in ignored_labels:
                    return compact

            action_lower = action.lower()
            for label in navigation_labels:
                if label.lower() in action_lower and label.lower().strip("+ ") not in ignored_labels:
                    return label

            click_match = re.search(
                r"\bclick(?:\s+on)?\s+([A-Z][A-Za-z0-9 +_-]{2,40}?)(?:\s+in|\s+from|\s+button|\s+action|$)",
                action,
            )
            if click_match:
                compact = " ".join(click_match.group(1).split()).strip()
                if compact and compact.lower().strip("+ ") not in ignored_labels:
                    return compact

        return navigation_labels[0] if navigation_labels else ""

    def _grounding_evidence_candidates(
        self,
        website_analysis: Dict[str, Any],
        objective: str | None = None,
    ) -> Dict[str, List[str]]:
        """Extract concise evidence snippets we can reuse to strengthen weak personas."""
        def _clean_list(values: Any, limit: int) -> List[str]:
            if not isinstance(values, list):
                return []
            cleaned = []
            for value in values:
                text = " ".join(str(value).strip().split())
                if text and text not in cleaned:
                    cleaned.append(text)
                if len(cleaned) >= limit:
                    break
            return cleaned

        journey = website_analysis.get("user_journey") or {}
        journey_steps = []
        if isinstance(journey, dict):
            journey_steps = _clean_list(journey.get("key_steps"), 4)

        workflow_context = self._workflow_context(website_analysis, objective)
        gherkin_actions = _clean_list(workflow_context.get("gherkin_actions"), 6)
        workflow_actions = _clean_list(workflow_context.get("primary_actions"), 6)
        workflow_fields = _clean_list(workflow_context.get("required_fields"), 6)
        workflow_targets = _clean_list(workflow_context.get("verification_targets"), 4)
        workflow_evidence = _clean_list(workflow_context.get("evidence_lines"), 6)

        return {
            "features": workflow_targets or _clean_list(website_analysis.get("key_features"), 4),
            "actions": gherkin_actions or workflow_actions or _clean_list(website_analysis.get("user_actions"), 4),
            "forms": workflow_fields or _clean_list(website_analysis.get("forms_and_inputs"), 4),
            "pain_points": _clean_list(website_analysis.get("user_pain_points"), 4),
            "journey_steps": workflow_evidence or journey_steps,
            "controls": self._grounding_control_phrases(website_analysis, objective),
        }

    def _enrich_persona_grounding(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
        objective: str | None = None,
    ) -> Dict[str, Any]:
        """Inject real crawl evidence into weak personas instead of accepting generic wording."""
        enriched = deepcopy(persona)
        evidence = self._grounding_evidence_candidates(website_analysis, objective)
        controls = evidence.get("controls") or []

        if not enriched.get("exploration_fonctionnalites"):
            enriched["exploration_fonctionnalites"] = controls[:3] or evidence["features"][:3] or evidence["forms"][:3]

        actions_site = enriched.get("actions_site") or []
        if isinstance(actions_site, list):
            cleaned_actions = [str(action).strip() for action in actions_site if str(action).strip()]
        else:
            cleaned_actions = []
        if len(cleaned_actions) < 3:
            for control in controls:
                grounded_action = f"Uses {control} when it clearly supports the next step."
                if grounded_action not in cleaned_actions:
                    cleaned_actions.append(grounded_action)
            cleaned_actions.extend(item for item in evidence["actions"] if item not in cleaned_actions)
            cleaned_actions.extend(item for item in evidence["journey_steps"] if item not in cleaned_actions)
        enriched["actions_site"] = cleaned_actions[:5]

        patterns = enriched.get("patterns_comportement") or []
        if not isinstance(patterns, list):
            patterns = []
        if not patterns and controls:
            patterns = [
                f"Uses {controls[0]} as a trust signal before moving forward."
            ]
            if len(controls) > 1:
                patterns.append(
                    f"Cross-checks {controls[1]} when the workflow feels ambiguous."
                )
        elif not patterns and evidence["features"]:
            patterns = [
                f"Uses {evidence['features'][0]} as a confidence signal before moving forward."
            ]
            if len(evidence["features"]) > 1:
                patterns.append(
                    f"Cross-checks {evidence['features'][1]} when the workflow feels ambiguous."
                )
        enriched["patterns_comportement"] = patterns

        pains = enriched.get("douleurs") or []
        if not isinstance(pains, list):
            pains = []
        if len(pains) < 2:
            for pain in evidence["pain_points"]:
                if pain not in pains:
                    pains.append(pain)
                if len(pains) >= 3:
                    break
        enriched["douleurs"] = pains

        summary_seed = (
            controls[:2]
            or evidence["features"][:2]
            or evidence["forms"][:2]
            or evidence["actions"][:2]
        )
        if summary_seed:
            summary_hint = ", ".join(summary_seed)
            profile = enriched.get("behavioral_profile") or {}
            if not isinstance(profile, dict):
                profile = {"summary": str(profile)}
            summary = str(profile.get("summary") or enriched.get("general_description") or "").strip()
            if summary_hint.lower() not in summary.lower():
                profile["summary"] = f"{summary} Focuses on {summary_hint}." if summary else f"Focuses on {summary_hint}."
            enriched["behavioral_profile"] = profile

        return self._sanitize_persona_content(enriched, website_analysis)

    def _ensure_concrete_behavior_markers(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
        objective: str | None = None,
    ) -> Dict[str, Any]:
        """Fill weak behavior fields with grounded, persona-like markers."""
        updated = deepcopy(persona)
        controls = self._grounding_control_phrases(website_analysis, objective, limit=6)
        evidence = self._grounding_evidence_candidates(website_analysis, objective)
        vitesse = str(updated.get("vitesse_navigation") or "").strip().lower()
        style = str(updated.get("style_navigation") or "").strip().lower()
        device = str(updated.get("device") or "").strip().lower()

        anchor = controls[0] if controls else (evidence["features"][0] if evidence["features"] else "visible workflow cues")
        secondary = (
            controls[1]
            if len(controls) > 1
            else (evidence["forms"][0] if evidence["forms"] else "required details")
        )
        commit_cue = controls[-1] if controls else "the final visible action"

        patterns = updated.get("patterns_comportement") or []
        if not isinstance(patterns, list):
            patterns = []
        patterns = [str(item).strip() for item in patterns if str(item).strip()]
        if len(patterns) < 2:
            if "prudent" in style or vitesse in {"lente", "lent"}:
                candidates = [
                    f"Uses {anchor} as the main signal that the current path still supports the goal.",
                    f"Slows down when {secondary} feels unclear and looks for a clearer visible cue before continuing.",
                    f"Treats {commit_cue} as the moment when the flow should feel complete and trustworthy.",
                ]
            elif "impulsif" in style or vitesse == "rapide":
                candidates = [
                    f"Uses {anchor} to keep momentum instead of over-checking every visible cue.",
                    f"Keeps moving unless {secondary} directly blocks the next step.",
                    f"Treats {commit_cue} as the point to finish quickly once the core details are in place.",
                ]
            else:
                candidates = [
                    f"Uses {anchor} as the main signal that the current path still supports the goal.",
                    f"Adjusts pace when {secondary} changes the visible next step.",
                    f"Treats {commit_cue} as the moment when the flow should feel complete and trustworthy.",
                ]
            for candidate in candidates:
                if candidate not in patterns:
                    patterns.append(candidate)
                if len(patterns) >= 3:
                    break
        updated["patterns_comportement"] = patterns[:4]

        specifics = updated.get("comportements_specifiques") or []
        if not isinstance(specifics, list):
            specifics = []
        specifics = [str(item).strip() for item in specifics if str(item).strip()]
        if len(specifics) < 2:
            if "prudent" in style or vitesse in {"lente", "lent"}:
                candidates = [
                    f"Rechecks {secondary} before using the next visible action.",
                    f"Uses {anchor} to stay oriented when the page reveals more than one possible next step.",
                    f"Looks for a visible confirmation cue before treating {commit_cue} as final.",
                ]
            elif "impulsif" in style or vitesse == "rapide":
                candidates = [
                    f"Skips extra review when {anchor} already points clearly toward the next action.",
                    f"Moves on quickly once {secondary} looks good enough to continue.",
                    f"Treats the first clear confirmation around {commit_cue} as enough to keep going.",
                ]
            else:
                candidates = [
                    f"Checks {secondary} once before using the next visible action.",
                    f"Uses {anchor} to stay oriented when the page reveals more than one possible next step.",
                    f"Looks for a visible confirmation cue before treating {commit_cue} as final.",
                ]
            if device == "mobile":
                candidates.append("Prefers the clearest visible path on smaller screens instead of scanning every available control.")
            elif device == "desktop":
                candidates.append("Uses the broader visible workspace to compare nearby cues before committing.")
            for candidate in candidates:
                if candidate not in specifics:
                    specifics.append(candidate)
                if len(specifics) >= 3:
                    break
        updated["comportements_specifiques"] = specifics[:4]

        return self._sanitize_persona_content(updated, website_analysis)

    @staticmethod
    def _site_evidence_text(website_analysis: Dict[str, Any]) -> str:
        parts: List[str] = []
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
    def _language_signal_counts(text: str) -> Dict[str, int]:
        """Estimate whether text skews English or French using lightweight lexical cues."""
        sample = f" {str(text or '').lower()} "
        english_markers = [
            " the ", " and ", " with ", " before ", " after ", " need ", " wants ",
            " uses ", " avoids ", " create ", " form ", " forms ", " project ",
            " quickly ", " checks ", " desktop ", " mobile ",
        ]
        french_markers = [
            " le ", " la ", " les ", " des ", " un ", " une ", " pour ", " avec ",
            " avant ", " apres ", " après ", " besoin ", " veut ", " utilise ",
            " evite ", " évite ", " creer ", " créer ", " formulaire ",
            " rapidement ", " verifie ", " vérifie ", " appareil ",
        ]
        return {
            "english": sum(marker in sample for marker in english_markers),
            "french": sum(marker in sample for marker in french_markers),
        }

    def _dominant_language(self, text: str) -> str:
        counts = self._language_signal_counts(text)
        if counts["english"] > counts["french"]:
            return "english"
        if counts["french"] > counts["english"]:
            return "french"
        return "unknown"

    def _preferred_persona_language(
        self,
        persona: Dict[str, Any] | None = None,
        shared_objective: str | None = None,
        website_analysis: Dict[str, Any] | None = None,
    ) -> str:
        """Infer a single preferred language so sanitization does not create mixed personas."""
        objective_candidates: List[str] = []
        if shared_objective:
            objective_candidates.append(str(shared_objective))
        if isinstance(persona, dict) and persona.get("objectif"):
            objective_candidates.append(str(persona.get("objectif") or ""))

        for candidate in objective_candidates:
            dominant_objective_language = self._dominant_language(candidate)
            if dominant_objective_language in {"english", "french"}:
                return dominant_objective_language

        samples: List[str] = []
        if isinstance(persona, dict):
            samples.extend(
                str(persona.get(key) or "")
                for key in ("objectif", "description", "general_description", "motivation_principale")
            )
        if isinstance(website_analysis, dict):
            samples.extend(
                str(website_analysis.get(key) or "")
                for key in ("primary_purpose", "description", "llm_context")
            )

        joined = " ".join(part for part in samples if part).strip()
        dominant = self._dominant_language(joined)
        return dominant if dominant in {"english", "french"} else "english"

    def _persona_has_mixed_language(self, persona: Dict[str, Any]) -> bool:
        """Flag personas that blend strong English and French signals across narrative fields."""
        key_sections = [
            str(persona.get("description") or ""),
            str(persona.get("general_description") or ""),
            str(persona.get("motivation_principale") or ""),
            " ".join(str(v) for v in (persona.get("patterns_comportement") or []) if v),
            " ".join(str(v) for v in (persona.get("comportements_specifiques") or []) if v),
        ]
        languages = {
            lang for lang in (self._dominant_language(section) for section in key_sections)
            if lang != "unknown"
        }
        return len(languages) > 1

    def _sanitize_mixed_language_personas(
        self,
        personas: List[Dict[str, Any]],
        target_language: str = "english",
    ) -> List[Dict[str, Any]]:
        """Rewrite mixed-language personas to be entirely in target language."""
        sanitized = []
        for persona in personas:
            if not self._persona_has_mixed_language(persona):
                sanitized.append(persona)
                continue

            # Rewrite key fields to target language
            fixed_persona = deepcopy(persona)
            fields_to_fix = [
                "objectif",
                "description",
                "general_description",
                "motivation_principale",
                "persona_title",
                "persona_type",
            ]
            
            for field in fields_to_fix:
                if field in fixed_persona:
                    value = str(fixed_persona[field]).strip()
                    if value:
                        # Rewrite to target language using the behavior rewriter
                        fixed_value = self._rewrite_behavior_item(
                            value,
                            {},  # Empty website_analysis - just using for language conversion
                            target_language=target_language,
                        )
                        fixed_persona[field] = fixed_value
            
            # Also fix list fields
            for field in ["patterns_comportement", "comportements_specifiques", "actions_site"]:
                if field in fixed_persona and isinstance(fixed_persona[field], list):
                    fixed_persona[field] = [
                        self._rewrite_behavior_item(
                            str(item).strip(),
                            {},
                            target_language=target_language,
                        )
                        for item in fixed_persona[field]
                        if item
                    ]
            
            sanitized.append(fixed_persona)
        
        return sanitized

    def _rewrite_unsupported_text(
        self,
        text: str,
        target_language: str = "english",
    ) -> str:
        """Replace unsupported invented behaviors with grounded generic phrasing."""
        value = " ".join(str(text).strip().split())
        if not value:
            return ""

        if target_language == "french":
            replacements = [
                (r"\bkeyboard shortcuts?\b", "des reperes de navigation familiers"),
                (r"\bshortcuts?\b", "des reperes de navigation familiers"),
                (r"\bdesigner\b", "l'espace de conception du formulaire"),
                (r"\bdrag(?:-|\s*)and(?:-|\s*)drop\b", "les controles visibles du constructeur"),
                (r"\bpreview\b", "la confirmation visible"),
                (r"\bproject association\b", "le contexte visible"),
                (r"\barchive(?:d)?\b", "l'etat visible"),
                (r"\bdraft\b", "l'etat visible"),
                (r"\bactive\b", "l'etat visible"),
                (r"\bvoice search\b", "une recherche guidee par le parcours visible"),
                (r"\bspeech input\b", "une saisie guidee par le parcours visible"),
                (r"\bnew tab\b", "un autre parcours visible"),
                (r"\bcompare layouts?\b", "compare les chemins disponibles"),
                (r"\bdark mode\b", "le confort visuel"),
                (r"\btheme toggle\b", "les reglages d'affichage"),
                (r"\btoggle theme\b", "les reglages d'affichage"),
                (r"\btoggle dark mode\b", "les reglages d'affichage"),
                (r"\breduce eye strain\b", "rester a l'aise pendant le parcours"),
            ]
        else:
            replacements = [
                (r"\bkeyboard shortcuts?\b", "familiar navigation cues"),
                (r"\bshortcuts?\b", "familiar navigation cues"),
                (r"\bdesigner\b", "the form-building workspace"),
                (r"\bdrag(?:-|\s*)and(?:-|\s*)drop\b", "visible builder controls"),
                (r"\bpreview\b", "visible confirmation"),
                (r"\bproject association\b", "visible context"),
                (r"\barchive(?:d)?\b", "the visible state"),
                (r"\bdraft\b", "the visible state"),
                (r"\bactive\b", "the visible state"),
                (r"\bvoice search\b", "the visible guided flow"),
                (r"\bspeech input\b", "the visible guided flow"),
                (r"\bnew tab\b", "another visible path"),
                (r"\bcompare layouts?\b", "compare available paths"),
                (r"\bdark mode\b", "visual comfort"),
                (r"\btheme toggle\b", "display settings"),
                (r"\btoggle theme\b", "display settings"),
                (r"\btoggle dark mode\b", "display settings"),
                (r"\breduce eye strain\b", "stay comfortable while scanning"),
            ]

        updated = value
        for pattern, replacement in replacements:
            updated = re.sub(pattern, replacement, updated, flags=re.IGNORECASE)
        if target_language == "french":
            updated = re.sub(r"\bfilter context\b", "contexte du champ", updated, flags=re.IGNORECASE)
        else:
            updated = re.sub(r"\bfilter context\b", "field context", updated, flags=re.IGNORECASE)
            updated = re.sub(
                r"\buses ([a-z][a-z0-9 *-]{2,40}) field context as\b",
                r"uses the \1 field as",
                updated,
                flags=re.IGNORECASE,
            )
        updated = re.sub(r"\s+", " ", updated).strip()
        return updated

    def _rewrite_objective_mismatch_text(
        self,
        text: str,
        website_analysis: Dict[str, Any],
        objective: str | None,
        target_language: str = "english",
    ) -> str:
        """Rewrite terms that conflict with the objective-relevant observed evidence."""
        value = " ".join(str(text).strip().split())
        if not value:
            return ""

        objective_lower = str(objective or "").lower()
        relevant_evidence = self._objective_relevant_evidence_text(website_analysis, objective)
        workflow_context = self._workflow_context(website_analysis, objective)
        primary_subject = str(workflow_context.get("primary_subject") or "").lower().strip() if isinstance(workflow_context, dict) else ""
        reference_fields = [str(item).strip() for item in (workflow_context.get("reference_fields") or [])] if isinstance(workflow_context, dict) else []

        if primary_subject == "project":
            value = re.sub(r"\bcreate funding round\b", "link the active funding round", value, flags=re.IGNORECASE)
            value = re.sub(r"\bsave funding round\b", "save the project", value, flags=re.IGNORECASE)
            value = re.sub(r"\bfunding round status\b", "the visible linked funding-round state", value, flags=re.IGNORECASE)
            if "funding round" in value.lower() and reference_fields:
                preferred_reference = next((label for label in reference_fields if "funding round" in label.lower()), reference_fields[0])
                value = re.sub(r"\bfunding rounds?\b", preferred_reference, value, flags=re.IGNORECASE)

        # Only apply form-builder-specific rewrites when the site is actually a form builder.
        # Checking objective for "create"+"form" alone is too broad — e.g. "create a support form"
        # on an e-commerce site would wrongly block "draft", "status", "project", etc.
        _form_builder_markers = [
            "form builder", "form designer", "field type", "text input",
            "paragraph input", "form step", "publish form", "add field",
        ]
        _is_form_builder = any(m in relevant_evidence for m in _form_builder_markers)

        if "create" in objective_lower and "form" in objective_lower and _is_form_builder:
            disallowed = {
                "draft": "the visible state",
                "active": "the visible state",
                "archived": "the visible state",
                "tagged": "properly configured",
                "preview": "visible confirmation",
                "swipe": "quick visible interactions",
                "reorder": "adjust",
            }
            if "project association" not in relevant_evidence:
                disallowed.update({
                    "project association": "the visible context",
                    "linked to project": "saved in the right context",
                    "project status": "visible state",
                    "project tags": "visible workflow details",
                    "project tag": "visible workflow detail",
                    "project type": "visible workflow type",
                    "project filter": "visible workflow filter",
                    "project filters": "visible workflow filters",
                })
            if "drag-and-drop" not in relevant_evidence and "drag and drop" not in relevant_evidence:
                disallowed.update({
                    "drag-and-drop": "visible builder controls",
                    "drag and drop": "visible builder controls",
                })
            if "status" not in relevant_evidence:
                disallowed["status"] = "visible state"
                disallowed["status label"] = "visible state cue"
                disallowed["status labels"] = "visible state cues"
            if "project" not in relevant_evidence:
                disallowed["project"] = "visible context"

            updated = value
            for term, replacement in disallowed.items():
                updated = re.sub(rf"\b{re.escape(term)}\b", replacement, updated, flags=re.IGNORECASE)
            updated = re.sub(r"\bvisible state and visible context\b", "visible required details", updated, flags=re.IGNORECASE)
            updated = re.sub(r"\bvisible context and visible state\b", "visible required details", updated, flags=re.IGNORECASE)
            updated = re.sub(r"\bvisible state or visible context\b", "visible required details", updated, flags=re.IGNORECASE)
            updated = re.sub(r"\bvisible context or visible state\b", "visible required details", updated, flags=re.IGNORECASE)
            updated = re.sub(r"\s+", " ", updated).strip()
            return updated

        return value

    def _grounded_ui_phrase(self, text: str, website_analysis: Dict[str, Any]) -> str:
        evidence_text = self._site_evidence_text(website_analysis)
        quoted = re.findall(r"['\"]([^'\"]{2,60})['\"]", text)
        for item in quoted:
            cleaned = item.strip().lower()
            if cleaned and cleaned not in evidence_text:
                text = text.replace(f"'{item}'", "the relevant workflow cues")
                text = text.replace(f'"{item}"', "the relevant workflow cues")
        return text

    def _rewrite_behavior_item(
        self,
        item: str,
        website_analysis: Dict[str, Any],
        target_language: str = "english",
    ) -> str:
        text = " ".join(str(item).strip().split())
        if not text:
            return ""

        lowered = text.lower()
        text = self._grounded_ui_phrase(text, website_analysis)
        if target_language == "french":
            replacements = [
                (r"^looks for .+ before proceeding$", "S'appuie sur les indices de contexte pour confirmer qu'il est dans le bon état avant d'avancer."),
                (r"^avoids creating .+ unless .+$", "N'avance que lorsque le contexte actuel soutient clairement le parcours de creation."),
                (r"^assumes .+ are not critical unless .+$", "Traite les libelles comme secondaires sauf s'ils signalent un vrai risque pour la tache."),
                (r"^skims .+ without validation$", "Parcourt rapidement le contexte et ne ralentit que si quelque chose semble risque ou flou."),
                (r"^skips .+ checks? if .+ is clear$", "Allege les verifications seulement lorsque le contexte autour parait deja fiable."),
                (r"^moves to create .+ immediately after .+$", "Passe vite a l'action des que le contexte semble assez sur."),
            ]
        else:
            replacements = [
                (r"^looks for .+ before proceeding$", "Uses contextual cues to confirm the current item is in the right state before proceeding."),
                (r"^avoids creating .+ unless .+$", "Only proceeds when the current context clearly supports the creation flow."),
                (r"^assumes .+ are not critical unless .+$", "Treats labels as secondary unless they signal a real risk to the task."),
                (r"^skims .+ without validation$", "Scans quickly for matching context and only slows down when something feels risky or unclear."),
                (r"^skips .+ checks? if .+ is clear$", "Relaxes cross-checking only when the surrounding context already feels reliable."),
                (r"^moves to create .+ immediately after .+$", "Acts quickly once the surrounding context feels like a safe match."),
            ]
        for pattern, replacement in replacements:
            if re.match(pattern, lowered):
                return replacement

        if target_language == "french":
            text = re.sub(r"^looks for\b", "Utilise", text, flags=re.IGNORECASE)
            text = re.sub(r"^checks?\b", "Utilise", text, flags=re.IGNORECASE)
            text = re.sub(r"^clicks?\b", "S'oriente vers", text, flags=re.IGNORECASE)
            text = re.sub(r"^selects?\b", "Choisit", text, flags=re.IGNORECASE)
            text = re.sub(r"^opens?\b", "Passe par", text, flags=re.IGNORECASE)
            text = re.sub(r"\bbutton\b", "action", text, flags=re.IGNORECASE)
            text = re.sub(r"\bdropdown\b", "options disponibles", text, flags=re.IGNORECASE)
            text = re.sub(r"\bfield\b", "contexte", text, flags=re.IGNORECASE)
        else:
            text = re.sub(r"^looks for\b", "Uses", text, flags=re.IGNORECASE)
            text = re.sub(r"^checks?\b", "Uses", text, flags=re.IGNORECASE)
            text = re.sub(r"^clicks?\b", "Moves toward", text, flags=re.IGNORECASE)
            text = re.sub(r"^selects?\b", "Chooses", text, flags=re.IGNORECASE)
            text = re.sub(r"^opens?\b", "Moves into", text, flags=re.IGNORECASE)
            text = re.sub(r"\bbutton\b", "action", text, flags=re.IGNORECASE)
            text = re.sub(r"\bdropdown\b", "available options", text, flags=re.IGNORECASE)
            text = re.sub(r"\bfield\b", "context", text, flags=re.IGNORECASE)
        text = re.sub(r"\s+", " ", text).strip()
        if text and not text.endswith("."):
            text += "."
        return text

    def _rewrite_action_step(
        self,
        item: str,
        website_analysis: Dict[str, Any],
        target_language: str = "english",
    ) -> str:
        text = " ".join(str(item).strip().split())
        if not text:
            return ""

        text = re.sub(r"https?://\S+", "le site" if target_language == "french" else "the website", text)
        text = self._grounded_ui_phrase(text, website_analysis)

        objective = website_analysis.get("test_objective") or website_analysis.get("objective") or ""
        workflow_context = self._workflow_context(website_analysis, objective)
        preferred_nav = self._preferred_start_navigation_label(website_analysis, objective)
        reference_fields = [
            str(value).strip().lower()
            for value in (workflow_context.get("reference_fields") or [])
            if str(value).strip()
        ] if isinstance(workflow_context, dict) else []
        precondition_terms: List[str] = []
        if isinstance(workflow_context, dict):
            for precondition in workflow_context.get("gherkin_preconditions") or []:
                precondition_text = str(precondition or "").strip().lower()
                match = re.search(
                    r"\b(?:a|an|the)\s+([a-z][a-z0-9 -]{2,50}?)(?:\s+has|\s+is|\s+exists|\s+was|\s+were|$)",
                    precondition_text,
                )
                if match:
                    term = " ".join(match.group(1).split()).strip()
                    if term:
                        precondition_terms.append(term)
        lower_text = text.lower()
        if (
            preferred_nav
            and "navigat" in lower_text
            and preferred_nav.lower() not in lower_text
            and any(reference_term and reference_term in lower_text for reference_term in reference_fields + precondition_terms)
        ):
            return (
                f"Naviguer vers {preferred_nav}."
                if target_language == "french"
                else f"Navigate to {preferred_nav}."
            )

        if target_language == "french":
            replacements = [
                (r"^open the website$", "Ouvrir la page d'accueil du site."),
                (r"^open the website and review the current state$", "Ouvrir la page d'accueil du site et reperer le chemin principal vers l'objectif."),
                (r"^hover over .+$", "Ouvrir la section de navigation la plus pertinente si elle est disponible."),
                (r"^wait \d+ seconds? .+$", "Patienter un court instant pour laisser apparaitre l'etat suivant, puis continuer si le chemin reste clair."),
                (r"^if no .+, click .+ and retry$", "Si l'etat attendu n'apparait pas, essayer une seule fois le parcours de reprise le plus visible."),
                (r"^select .+ if visible, then click .+$", "Choisir l'option la plus coherente avec le contexte actuel puis poursuivre vers l'etape visible suivante."),
                (r"^verify .+ by checking .+$", "Confirmer que le resultat attendu apparait bien dans le flux courant ou la vue liste."),
                (r"^give up if no .+ after \d+ seconds?$", "Arreter si le chemin attendu ne devient toujours pas disponible apres un effort raisonnable."),
            ]
        else:
            replacements = [
                (r"^open the website$", "Open the website homepage."),
                (r"^open the website and review the current state$", "Open the website homepage and scan for the main path toward the objective."),
                (r"^hover over .+$", "Open the relevant navigation section if it is available."),
                (r"^wait \d+ seconds? .+$", "Pause briefly for the next page or state to appear, then continue if the path is clear."),
                (r"^if no .+, click .+ and retry$", "If the expected next state does not appear, try the most relevant visible recovery path once."),
                (r"^select .+ if visible, then click .+$", "Choose the option that best matches the current context and continue to the next visible step."),
                (r"^verify .+ by checking .+$", "Confirm that the expected result appears in the current workflow or list view."),
                (r"^give up if no .+ after \d+ seconds?$", "Stop if the expected path never becomes available after a reasonable attempt."),
            ]
        lowered = text.lower().rstrip(".")
        for pattern, replacement in replacements:
            if re.match(pattern, lowered):
                return replacement

        if target_language == "french":
            text = re.sub(r"\bhover over\b", "ouvrir", text, flags=re.IGNORECASE)
            text = re.sub(r"\bclick the top navigation menu to access\b", "Ouvrir la navigation puis aller vers", text, flags=re.IGNORECASE)
            text = re.sub(r"\bclick\b", "Selectionner", text, flags=re.IGNORECASE)
            text = re.sub(r"\bwait \d+ seconds?\b", "Patienter brievement", text, flags=re.IGNORECASE)
            text = re.sub(r"\bretry\b", "reessayer une fois", text, flags=re.IGNORECASE)
            text = re.sub(r"\bpage title\b", "etat courant de la page", text, flags=re.IGNORECASE)
        else:
            text = re.sub(r"\bhover over\b", "open", text, flags=re.IGNORECASE)
            text = re.sub(r"\bclick the top navigation menu to access\b", "Open the navigation and go to", text, flags=re.IGNORECASE)
            text = re.sub(r"\bclick\b", "Select", text, flags=re.IGNORECASE)
            text = re.sub(r"\bwait \d+ seconds?\b", "Wait briefly", text, flags=re.IGNORECASE)
            text = re.sub(r"\bretry\b", "try once more", text, flags=re.IGNORECASE)
            text = re.sub(r"\bpage title\b", "current page state", text, flags=re.IGNORECASE)
        text = re.sub(r"\s+", " ", text).strip()
        if text and not text.endswith("."):
            text += "."
        return text

    @staticmethod
    def _clean_scraped_artifacts(text: str) -> str:
        """Remove crawler and encoding artifacts that should not leak into persona copy."""
        value = str(text or "")
        value = re.sub(r"\bm\s*\$\s*r\b", "M&R", value, flags=re.IGNORECASE)
        value = re.sub(r"\bm\s*&\s*r\b", "M&R", value, flags=re.IGNORECASE)
        value = re.sub(r"\s+", " ", value).strip()
        return value

    @classmethod
    def _humanized_control_cue(cls, text: str) -> str:
        """Turn raw UI-control labels into persona-safe behavioral cues."""
        value = cls._clean_scraped_artifacts(text)
        value = re.sub(r"\bfilter\s+field\b", "cue", value, flags=re.IGNORECASE)
        value = re.sub(r"\b(field|textbox|combobox|dropdown|button|sidebar)\b", "cue", value, flags=re.IGNORECASE)
        value = re.sub(r"\bsearch\s+all\s+columns\b", "search context", value, flags=re.IGNORECASE)
        value = re.sub(r"\bsort\s+ascending\b|\bpin\s+column\b", "table context", value, flags=re.IGNORECASE)
        if re.fullmatch(r"projects?", value, flags=re.IGNORECASE):
            value = "project context"
        elif re.fullmatch(r"funding rounds?", value, flags=re.IGNORECASE):
            value = "funding-round context"
        elif re.fullmatch(r"forms?", value, flags=re.IGNORECASE):
            value = "form context"
        elif re.fullmatch(r"users?", value, flags=re.IGNORECASE):
            value = "user-management context"
        value = re.sub(r"\bcue\s+cue\b", "cue", value, flags=re.IGNORECASE)
        value = re.sub(r"\s+", " ", value).strip(" .,:;")
        return value or "visible workflow cues"

    def _sanitize_persona_content(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        cleaned = deepcopy(persona)
        objective = cleaned.get("objectif")
        target_language = self._preferred_persona_language(
            persona=cleaned,
            shared_objective=cleaned.get("objectif"),
            website_analysis=website_analysis,
        )

        for key in ("description", "general_description", "motivation_principale", "persona_title", "persona_type"):
            value = cleaned.get(key)
            if value:
                cleaned[key] = self._rewrite_objective_mismatch_text(
                    self._rewrite_unsupported_text(self._clean_scraped_artifacts(str(value)), target_language=target_language),
                    website_analysis,
                    objective,
                    target_language=target_language,
                )

        motivation = str(cleaned.get("motivation_principale") or "").strip()
        if self._motivation_restates_objective(motivation, objective):
            cleaned["motivation_principale"] = self._default_human_motivation(
                cleaned,
                website_analysis,
                objective,
                int(cleaned.get("index") or 1),
            )

        behavioral_profile = cleaned.get("behavioral_profile") or {}
        if isinstance(behavioral_profile, dict):
            for key, value in list(behavioral_profile.items()):
                if value:
                    behavioral_profile[key] = self._rewrite_objective_mismatch_text(
                        self._rewrite_unsupported_text(self._clean_scraped_artifacts(str(value)), target_language=target_language),
                        website_analysis,
                        objective,
                        target_language=target_language,
                    )
            cleaned["behavioral_profile"] = behavioral_profile

        for key in ("patterns_comportement", "comportements_specifiques"):
            values = cleaned.get(key) or []
            if isinstance(values, list):
                normalized = [
                    self._rewrite_behavior_item(
                        self._rewrite_objective_mismatch_text(
                            self._rewrite_unsupported_text(self._humanized_control_cue(value), target_language=target_language),
                            website_analysis,
                            objective,
                            target_language=target_language,
                        ),
                        website_analysis,
                        target_language=target_language,
                    )
                    for value in values
                    if str(value).strip()
                ]
                deduped = list(dict.fromkeys(v for v in normalized if v))
                cleaned[key] = deduped[:4]

        for key in ("actions_site", "exploration_fonctionnalites", "douleurs"):
            values = cleaned.get(key) or []
            if isinstance(values, list):
                if key == "actions_site":
                    normalized_values = [
                        self._rewrite_action_step(
                            self._rewrite_objective_mismatch_text(
                                self._rewrite_unsupported_text(self._clean_scraped_artifacts(value), target_language=target_language),
                                website_analysis,
                                objective,
                                target_language=target_language,
                            ),
                            website_analysis,
                            target_language=target_language,
                        )
                        for value in values
                        if str(value).strip()
                    ]
                else:
                    normalized_values = [
                        self._rewrite_objective_mismatch_text(
                            self._rewrite_unsupported_text(self._clean_scraped_artifacts(str(value)), target_language=target_language),
                            website_analysis,
                            objective,
                            target_language=target_language,
                        )
                        for value in values
                        if str(value).strip()
                    ]
                deduped_values = list(dict.fromkeys(v for v in normalized_values if v))
                cleaned[key] = deduped_values[:6 if key == "actions_site" else 4]

        cleaned = self._align_persona_name_references(cleaned)
        cleaned = self._neutralize_gendered_pronouns(cleaned)
        return cleaned

    @staticmethod
    def _align_persona_name_references(persona: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure narrative fields reference the actual persona name consistently."""
        cleaned = deepcopy(persona)
        persona_name = " ".join(str(cleaned.get("nom") or "").split()).strip()
        if not persona_name:
            return cleaned

        text_fields = ["description", "general_description", "motivation_principale"]
        profile_fields = [
            "summary", "navigation_pattern", "decision_style", "exploration_depth",
            "friction_tolerance", "attention_style", "exit_behavior", "risk_appetite",
            "patience_pattern", "quitting_rule", "detail_focus", "confidence_threshold",
        ]

        def replace_leading_name(text: str) -> str:
            value = " ".join(str(text or "").split()).strip()
            if not value:
                return value
            patterns = [
                rf"^(?!{re.escape(persona_name)}\b)([A-Z][a-z]{{2,}})\b(?=\s+(?:is|uses|wants|needs|makes|keeps|prefers|moves|treats|acts|relies|stays)\b)",
                rf"^(?!{re.escape(persona_name)}\b)([A-Z][a-z]{{2,}})\b(?=\s+['’]s\b)",
            ]
            updated = value
            for pattern in patterns:
                updated = re.sub(pattern, persona_name, updated)
            return updated

        for key in text_fields:
            if cleaned.get(key):
                cleaned[key] = replace_leading_name(str(cleaned.get(key)))

        profile = cleaned.get("behavioral_profile") or {}
        if isinstance(profile, dict):
            for key in profile_fields:
                if profile.get(key):
                    profile[key] = replace_leading_name(str(profile.get(key)))
            cleaned["behavioral_profile"] = profile

        for key in ("patterns_comportement", "comportements_specifiques"):
            values = cleaned.get(key) or []
            if isinstance(values, list):
                cleaned[key] = [replace_leading_name(str(value)) for value in values if str(value).strip()]

        return cleaned

    @staticmethod
    def _neutralize_gendered_pronouns(persona: Dict[str, Any]) -> Dict[str, Any]:
        """Keep persona text in neutral English to avoid wrong gender assumptions."""
        cleaned = deepcopy(persona)

        replacements = [
            (r"\bhe is\b", "they are"),
            (r"\bshe is\b", "they are"),
            (r"\bhe decides\b", "they decide"),
            (r"\bshe decides\b", "they decide"),
            (r"\bhe makes\b", "they make"),
            (r"\bshe makes\b", "they make"),
            (r"\bhe relies\b", "they rely"),
            (r"\bshe relies\b", "they rely"),
            (r"\bhe keeps\b", "they keep"),
            (r"\bshe keeps\b", "they keep"),
            (r"\bhe treats\b", "they treat"),
            (r"\bshe treats\b", "they treat"),
            (r"\bhe wants\b", "they want"),
            (r"\bshe wants\b", "they want"),
            (r"\bhe needs\b", "they need"),
            (r"\bshe needs\b", "they need"),
            (r"\bhis\b", "their"),
            (r"\bher\b", "their"),
            (r"\bhim\b", "them"),
        ]

        def neutralize(text: str) -> str:
            updated = str(text or "")
            for pattern, replacement in replacements:
                updated = re.sub(pattern, replacement, updated, flags=re.IGNORECASE)
            updated = re.sub(r"\bThey is\b", "They are", updated)
            updated = re.sub(r"\bthey is\b", "they are", updated)
            return updated

        text_fields = ["description", "general_description", "motivation_principale"]
        for key in text_fields:
            if cleaned.get(key):
                cleaned[key] = neutralize(str(cleaned.get(key)))

        profile = cleaned.get("behavioral_profile") or {}
        if isinstance(profile, dict):
            for key, value in list(profile.items()):
                if value:
                    profile[key] = neutralize(str(value))
            cleaned["behavioral_profile"] = profile

        for key in ("patterns_comportement", "comportements_specifiques"):
            values = cleaned.get(key) or []
            if isinstance(values, list):
                cleaned[key] = [neutralize(str(value)) for value in values if str(value).strip()]

        return cleaned

    def _deduplicate_persona_labels(self, personas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Avoid repeated titles/types when the model copies the same wording."""
        seen_titles: Dict[str, int] = {}
        seen_types: Dict[str, int] = {}

        for persona in personas:
            title = str(persona.get("persona_title") or "").strip()
            if title:
                title_key = title.lower()
                seen_titles[title_key] = seen_titles.get(title_key, 0) + 1
                if seen_titles[title_key] > 1:
                    persona["persona_title"] = f"{title} {seen_titles[title_key]}"

            persona_type = str(persona.get("persona_type") or "").strip()
            if persona_type:
                type_key = persona_type.lower()
                seen_types[type_key] = seen_types.get(type_key, 0) + 1
                if seen_types[type_key] > 1:
                    persona["persona_type"] = f"{persona_type} {seen_types[type_key]}"

        return personas

    def _extract_json_array(self, response_text: Any) -> List[Dict[str, Any]]:
        """Extract a JSON array from a model response with improved robustness."""
        if isinstance(response_text, list):
            return response_text

        if not isinstance(response_text, str):
            response_text = str(response_text)

        cleaned = re.sub(r"```(?:json)?\s*", "", response_text)
        cleaned = re.sub(r"\s*```", "", cleaned)

        start_idx = cleaned.find("[")
        if start_idx == -1:
            raise ValueError("No JSON array found in LLM response")

        # Track bracket matching more carefully
        in_string = False
        escape = False
        depth = 0
        end_idx = -1
        for index in range(start_idx, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    end_idx = index + 1
                    break

        # CRITICAL: Try all candidates in order of likelihood
        candidate_texts: List[str] = []
        
        # First choice: properly balanced array (if found)
        if end_idx != -1:
            candidate_texts.append(cleaned[start_idx:end_idx])
        
        # Second choice: from start to last ] in response
        last_close = cleaned.rfind("]")
        if last_close != -1 and last_close + 1 > start_idx and (end_idx == -1 or last_close + 1 != end_idx):
            candidate_texts.append(cleaned[start_idx:last_close + 1])
        
        # Also try closing an incomplete array by adding missing ]
        if end_idx == -1 and last_close > start_idx:
            # Try appending ] multiple times to close potentially nested structures
            for num_closes in range(1, 4):
                candidate_texts.append(cleaned[start_idx:last_close + 1] + "]" * num_closes)

        repaired_candidates: List[str] = []
        for candidate in candidate_texts:
            repaired_candidates.append(candidate)
            repaired_candidates.append(re.sub(r"}\s*(?={)", "}, ", candidate))
            repaired_candidates.append(re.sub(r'("\s*)(?="[^"]+"\s*:)', r'", ', candidate))
            repaired_candidates.append(re.sub(r'(\btrue\b|\bfalse\b|\bnull\b|\d)\s*(?="[^"]+"\s*:)', r"\1, ", candidate))
            repaired_candidates.append(re.sub(r'([}\]0-9"])\s*(?="[^"]+"\s*:)', r"\1, ", candidate))
            repaired_candidates.append(re.sub(r'([}\]"])\s*(?=\{)', r"\1, ", candidate))

        candidate_texts = list(dict.fromkeys(repaired_candidates))

        decoder = json.JSONDecoder()
        parse_errors: List[str] = []
        
        for candidate in candidate_texts:
            # Remove trailing commas before ] or }
            json_text = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                parsed = json.loads(json_text)
                if isinstance(parsed, list):
                    return parsed
                elif isinstance(parsed, dict):
                    # Single object mistaken for array - wrap it
                    return [parsed]
            except (json.JSONDecodeError, ValueError) as exc:
                parse_errors.append(str(exc))
                # Try raw_decode
                try:
                    parsed, _ = decoder.raw_decode(json_text)
                    if isinstance(parsed, list):
                        return parsed
                    elif isinstance(parsed, dict):
                        return [parsed]
                except json.JSONDecodeError as raw_exc:
                    parse_errors.append(raw_exc.msg if hasattr(raw_exc, 'msg') else str(raw_exc))

        # Last resort: Salvage by extracting individual objects from broken JSON
        partial_items: List[Dict[str, Any]] = []
        obj_start = cleaned.find("{", start_idx)
        if obj_start != -1:
            cursor = obj_start
            max_attempts = 50  # Prevent infinite loops
            attempts = 0
            while cursor < len(cleaned) and attempts < max_attempts:
                attempts += 1
                # Skip whitespace and commas
                while cursor < len(cleaned) and cleaned[cursor] in " \r\n\t,":
                    cursor += 1
                if cursor >= len(cleaned) or cleaned[cursor] != "{":
                    break
                try:
                    parsed, end_pos = decoder.raw_decode(cleaned[cursor:])
                    if isinstance(parsed, dict):
                        partial_items.append(parsed)
                    cursor += end_pos
                except json.JSONDecodeError:
                    cursor += 1
            if partial_items:
                return partial_items

        # If we got here, we really couldn't parse anything
        error_msg = "Invalid JSON array in LLM response"
        if parse_errors:
            error_msg += ": " + "; ".join(dict.fromkeys(parse_errors[:3]))  # Show first 3 errors
        raise ValueError(error_msg)

    @staticmethod
    def _repair_json_like_text(response_text: str) -> str:
        """Apply conservative text repairs for common malformed JSON patterns."""
        text = str(response_text or "")
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```", "", text)
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("\u2018", "'").replace("\u2019", "'")

        start_idx = text.find("[")
        if start_idx > 0:
            text = text[start_idx:]

        text = re.sub(r",\s*([}\]])", r"\1", text)
        text = re.sub(r"}\s*(?={)", "}, ", text)
        text = re.sub(r'("\s*)(?="[^"]+"\s*:)', r'", ', text)
        text = re.sub(r'([}\]0-9"])\s*(?="[^"]+"\s*:)', r"\1, ", text)
        text = re.sub(r'([}\]"])\s*(?=\{)', r"\1, ", text)
        text = re.sub(r'([}\]"])\s*(?=\[)', r"\1, ", text)
        return text.strip()

    def _persona_json_contract(self, num_personas: int) -> str:
        """Return the minimum schema the LLM must satisfy for persona batches."""
        return f"""
Return exactly {num_personas} objects in one JSON array. Each object must include:
- "nom": distinct natural first name
- "objectif": exact shared objective
- "persona_title": distinct user profile title
- "persona_type": same or similar to persona_title
- "description": short grounded behavioral summary
- "general_description": one paragraph
- "behavioral_profile": object with summary, navigation_pattern, decision_style, exploration_depth, friction_tolerance, attention_style, exit_behavior, risk_appetite, patience_pattern, quitting_rule, detail_focus, confidence_threshold
- "device": "desktop" or "mobile"
- "vitesse_navigation": "lente", "moyenne", or "rapide"
- "style_navigation": "prudent", "direct", "verification-first", or "impulsif"
- "patience_attente_sec": integer
- "tolerance_erreurs": "faible", "normale", or "haute"
- "actions_site": array of 3-5 grounded actions
- "patterns_comportement": array of 2-4 human behavior patterns
- "exploration_fonctionnalites": array of 2-5 observed site areas or cues
- "comportements_specifiques": array of 3 concrete habits
- "motivation_principale": human motivation
- "douleurs": array of 2-4 frustrations
The first character of the response must be "[" and the last character must be "]".
"""

    def _repair_persona_batch_with_llm(self, raw_response: str, system_instruction: str) -> List[Dict[str, Any]]:
        """Ask the model to repair malformed JSON without regenerating the semantic content."""
        repair_prompt = f"""
The previous response was intended to be a valid JSON array of persona objects, but it was malformed.

Repair the JSON formatting only.
- Keep the same persona content and same number of personas when possible.
- Return one valid JSON array only.
- Do not add markdown, explanation, or prose.

Malformed response:
{raw_response}
"""

        repair_response = self.llm.invoke(
            [
                SystemMessage(
                    content=(
                        f"{system_instruction} "
                        "You are now acting as a JSON repair assistant. "
                        "Return one valid JSON array only."
                    )
                ),
                HumanMessage(content=repair_prompt),
            ]
        )
        repaired_content = self._repair_json_like_text(self._response_content_to_text(repair_response.content))
        return self._extract_json_array(repaired_content)

    @staticmethod
    def _is_soft_quality_issue(issue: str) -> bool:
        """Return True for quality issues we can tolerate in the final rescue pass."""
        issue_lower = issue.lower()
        return (
            "not behaviorally distinct enough" in issue_lower
        )

    def _context_evidence_terms(self, website_analysis: Dict[str, Any]) -> List[str]:
        """Collect concrete evidence terms from website analysis for grounding checks."""
        terms: List[str] = []

        for key in ["key_features", "user_actions", "forms_and_inputs", "user_pain_points"]:
            values = website_analysis.get(key) or []
            if isinstance(values, list):
                terms.extend(str(v).strip().lower() for v in values if str(v).strip())

        journey = website_analysis.get("user_journey") or {}
        if isinstance(journey, dict):
            terms.extend(str(v).strip().lower() for v in journey.get("key_steps", []) if str(v).strip())
            for key in ["entry_point", "conversion_goal"]:
                value = str(journey.get(key, "")).strip().lower()
                if value:
                    terms.append(value)

        primary_purpose = str(website_analysis.get("primary_purpose") or "").strip().lower()
        if primary_purpose:
            terms.append(primary_purpose)

        deduped: List[str] = []
        seen = set()
        for term in terms:
            compact = " ".join(term.split())
            if compact and compact not in seen:
                deduped.append(compact)
                seen.add(compact)
        return deduped

    def _persona_text_parts(self, persona: Dict[str, Any]) -> List[str]:
        """Flatten persona fields into comparable text snippets."""
        parts: List[str] = []
        for key in [
            "description",
            "general_description",
            "persona_title",
            "persona_type",
            "motivation_principale",
        ]:
            value = persona.get(key)
            if value:
                parts.append(str(value))

        for key in ["actions_site", "patterns_comportement", "exploration_fonctionnalites", "comportements_specifiques", "douleurs"]:
            values = persona.get(key) or []
            if isinstance(values, list):
                parts.extend(str(v) for v in values if v)

        profile = persona.get("behavioral_profile") or {}
        if isinstance(profile, dict):
            parts.extend(str(v) for v in profile.values() if v)
        return parts

    def _unsupported_behavior_hits(self, persona: Dict[str, Any], website_analysis: Dict[str, Any]) -> List[str]:
        """Detect behaviors that appear invented rather than grounded in analyzed context."""
        text = " ".join(self._persona_text_parts(persona)).lower()
        evidence_terms = self._context_evidence_terms(website_analysis)
        workflow_context = self._workflow_context(website_analysis, persona.get("objectif"))
        workflow_text = " ".join(
            str(item).lower()
            for bucket in ("grounding_terms", "reference_fields", "required_fields", "verification_targets")
            for item in ((workflow_context.get(bucket) or []) if isinstance(workflow_context, dict) else [])
        )

        suspicious_phrases = [
            "voice search",
            "keyboard shortcuts",
            "shortcut",
            "new tab",
            "compare layouts",
            "designer",
            "speech input",
            "hotkey",
            "responsive if it is unresponsive",
            "dark mode",
            "toggle dark mode",
            "theme toggle",
            "toggle theme",
            "reduce eye strain",
            "drag-and-drop",
            "drag and drop",
            "preview",
            "project association",
            "linked to correct project",
            "project tag",
            "project tags",
            "project filter",
            "project filters",
            "project type",
            "draft",
            "project status",
            "status tracking",
            "status label",
            "status labels",
            "swipe",
            "reorder",
        ]

        hits: List[str] = []
        objective = str(persona.get("objectif") or "")
        objective_relevant_evidence = self._objective_relevant_evidence_text(website_analysis, objective)
        if "create" in objective.lower() and "form" in objective.lower():
            for phrase in [
                "status",
                "project",
                "draft",
                "active",
                "archived",
                "project association",
                "linked to correct project",
                "tagged",
                "preview",
                "drag-and-drop",
                "drag and drop",
                "project tag",
                "project tags",
                "project filter",
                "project filters",
                "project type",
                "status label",
                "status labels",
                "swipe",
                "reorder",
            ]:
                if phrase in text and phrase not in objective_relevant_evidence:
                    hits.append(phrase)

        for phrase in suspicious_phrases:
            if phrase in text and not any(phrase in evidence for evidence in evidence_terms):
                if phrase in {"project status", "status label", "status labels"} and phrase in workflow_text:
                    continue
                if phrase == "designer" and any(
                    hint in text or any(hint in evidence for evidence in evidence_terms)
                    for hint in ["form builder", "form editor", "form-building workspace", "builder workspace"]
                ):
                    continue
                negated = any(
                    token in text
                    for token in [
                        f"no {phrase}",
                        f"not {phrase}",
                        f"without {phrase}",
                        f"avoid {phrase}",
                        f"doesn't use {phrase}",
                        f"does not use {phrase}",
                        f"never uses {phrase}",
                    ]
                )
                if negated:
                    continue
                hits.append(phrase)
        return hits

    def _script_like_behavior_hits(self, persona: Dict[str, Any]) -> List[str]:
        """Detect behavior phrasing that reads like a literal UI script instead of a persona."""
        hits: List[str] = []
        behavior_lists = []
        # `actions_site` is allowed to stay concrete and ordered. We only flag
        # behavior fields that should read like human tendencies rather than QA steps.
        for key in ["comportements_specifiques", "patterns_comportement"]:
            values = persona.get(key) or []
            if isinstance(values, list):
                behavior_lists.extend(str(v).strip() for v in values if str(v).strip())

        script_patterns = [
            r"^(clicks?|taps?|opens?|selects?|checks?)\s+[\"'`]",
            r"^(clicks?|taps?|opens?|selects?|checks?)\s+‘",
            r"^(looks for|skips|pauses to|repeats)\b",
            r"^(moves to|goes to)\b.+\b(immediately|right away|directly)\b",
            r"\bbutton\b",
            r"\bfield\b",
            r"\bdropdown\b",
            r"\bfilter field\b",
            r"\bsidebar\b",
            r"\bfilter match\b",
            r"\breference checks?\b",
            r"\bdraft\b",
            r"\bactive\b",
            r"\barchived\b",
            r"\bproject association\b",
            r"\bdrag(?:-|\s*)and(?:-|\s*)drop\b",
        ]

        allowed_behavior_markers = [
            "tends to",
            "prefers to",
            "usually",
            "uses",
            "relies on",
            "starts by",
            "before acting",
            "before committing",
            "to reduce",
            "to avoid",
            "to lower",
            "to confirm",
            "to verify",
            "status cues",
            "confirmation cues",
            "context clues",
            "project name",
            "record context",
        ]

        for item in behavior_lists:
            lowered = item.lower()
            if len(lowered.split()) < 5:
                continue
            matched = [pattern for pattern in script_patterns if re.search(pattern, lowered)]
            explicit_ui_reference = any(token in lowered for token in ['"', "'", "`", "‘", "’", "button", "field", "dropdown", "sidebar"])
            if matched and explicit_ui_reference and not any(
                phrase in lowered for phrase in allowed_behavior_markers
            ):
                hits.append(item)
        return hits

    def _has_site_grounding(self, persona: Dict[str, Any], website_analysis: Dict[str, Any]) -> bool:
        """Check whether the persona mentions observed site-specific elements."""
        haystack = " ".join(self._persona_text_parts(persona)).lower()
        objective = str(persona.get("objectif") or "")
        context_terms = self._objective_relevant_terms(website_analysis, objective) or self._context_evidence_terms(website_analysis)

        for term in context_terms[:20]:
            stripped = term.strip()
            if len(stripped) >= 4 and stripped in haystack:
                return True

        grounding_tokens: set[str] = set()
        generic_tokens = {
            "create", "form", "forms", "builder", "visible", "workflow", "required",
            "details", "context", "field", "fields", "input", "page", "site",
        }
        for term in context_terms[:20]:
            for token in re.findall(r"[a-z0-9]+", term.lower()):
                if len(token) >= 4 and token not in generic_tokens:
                    grounding_tokens.add(token)
        if grounding_tokens:
            haystack_tokens = self._normalized_tokens(haystack)
            if len(grounding_tokens & haystack_tokens) >= 2:
                return True
        return False

    @staticmethod
    def _normalized_tokens(text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", str(text or "")).lower())
        stopwords = {
            "the", "and", "with", "that", "this", "from", "into", "their", "they", "them",
            "uses", "using", "need", "needs", "wants", "want", "before", "after", "when",
            "pour", "avec", "dans", "leur", "leurs", "des", "une", "les", "est", "sont",
            "create", "creating", "form", "forms", "creer", "créer", "formulaire", "website",
        }
        return {token for token in tokens if len(token) > 2 and token not in stopwords}

    @staticmethod
    def _distinctive_behavior_tokens(persona: Dict[str, Any]) -> set[str]:
        """Extract signal tokens that differentiate persona operating style."""
        values: List[str] = []
        for key in [
            "persona_title",
            "persona_type",
            "motivation_principale",
            "description",
            "general_description",
        ]:
            value = persona.get(key)
            if value:
                values.append(str(value))

        profile = persona.get("behavioral_profile") or {}
        if isinstance(profile, dict):
            for key in [
                "navigation_pattern",
                "decision_style",
                "exploration_depth",
                "friction_tolerance",
                "attention_style",
                "exit_behavior",
                "risk_appetite",
                "patience_pattern",
                "quitting_rule",
                "detail_focus",
                "confidence_threshold",
            ]:
                value = profile.get(key)
                if value:
                    values.append(str(value))

        for key in ["patterns_comportement", "comportements_specifiques", "douleurs"]:
            entries = persona.get(key) or []
            if isinstance(entries, list):
                values.extend(str(entry) for entry in entries if entry)

        return PersonaGenerator._normalized_tokens(" ".join(values))

    @staticmethod
    def _behavioral_dimensions(persona: Dict[str, Any]) -> set[str]:
        """Bucket persona behavior into broad dimensions so near-duplicates are caught."""
        values: List[str] = []
        profile = persona.get("behavioral_profile") or {}
        if isinstance(profile, dict):
            values.extend(str(v) for v in profile.values() if v)
        for key in ["description", "general_description", "motivation_principale", "patterns_comportement", "comportements_specifiques"]:
            value = persona.get(key)
            if isinstance(value, list):
                values.extend(str(v) for v in value if v)
            elif value:
                values.append(str(value))

        text = " ".join(values).lower()
        dimensions: set[str] = set()
        dimension_markers = {
            "speed": ["quick", "quickly", "fast", "rapid", "deadline", "urgent", "time pressure"],
            "verification": ["confirm", "verification", "verify", "double-check", "cross-check", "audit"],
            "status": ["status", "active", "archived", "version", "history"],
            "context": ["context", "project ref", "project", "record", "alignment", "match", "mismatch"],
            "risk": ["risk", "safe", "cautious", "compliance", "wrong", "rework"],
            "recovery": ["recover", "retry", "fallback", "backtrack", "error", "blocked"],
            "exploration": ["explore", "browse", "inspect", "scan", "compare"],
        }
        for label, markers in dimension_markers.items():
            if any(marker in text for marker in markers):
                dimensions.add(label)
        return dimensions

    def _personas_too_similar(self, left: Dict[str, Any], right: Dict[str, Any]) -> bool:
        """Catch personas that are just light rewrites of each other."""
        left_text = " ".join(self._persona_text_parts(left))
        right_text = " ".join(self._persona_text_parts(right))
        left_tokens = self._normalized_tokens(left_text)
        right_tokens = self._normalized_tokens(right_text)
        if not left_tokens or not right_tokens:
            return False

        overlap = len(left_tokens & right_tokens) / max(1, len(left_tokens | right_tokens))
        same_device = str(left.get("device") or "").strip().lower() == str(right.get("device") or "").strip().lower()
        same_objective = self._normalize_objective_text(left.get("objectif")) == self._normalize_objective_text(right.get("objectif"))
        left_behavior = self._distinctive_behavior_tokens(left)
        right_behavior = self._distinctive_behavior_tokens(right)
        behavior_overlap = 0.0
        if left_behavior and right_behavior:
            behavior_overlap = len(left_behavior & right_behavior) / max(1, len(left_behavior | right_behavior))

        left_dimensions = self._behavioral_dimensions(left)
        right_dimensions = self._behavioral_dimensions(right)
        shared_dimensions = left_dimensions & right_dimensions
        narrow_dimension_set = bool(shared_dimensions) and len(shared_dimensions) >= min(len(left_dimensions), len(right_dimensions), 3)

        # Same-objective batches share domain vocabulary by design; use a looser lexical
        # threshold so behavioral differences (speed, style, risk-tolerance) still count.
        lexical_threshold = 0.62 if same_objective else 0.48
        return same_objective and (
            (same_device and overlap >= lexical_threshold)
            or behavior_overlap >= 0.72
            or (same_device and behavior_overlap >= 0.6 and narrow_dimension_set)
        )

    def _persona_similarity_ratio(self, left: Dict[str, Any], right: Dict[str, Any]) -> float:
        """Estimate how close two personas are on wording and operating style."""
        left_text = " ".join(self._persona_text_parts(left))
        right_text = " ".join(self._persona_text_parts(right))
        left_tokens = self._normalized_tokens(left_text)
        right_tokens = self._normalized_tokens(right_text)
        lexical_overlap = 0.0
        if left_tokens and right_tokens:
            lexical_overlap = len(left_tokens & right_tokens) / max(1, len(left_tokens | right_tokens))

        left_behavior = self._distinctive_behavior_tokens(left)
        right_behavior = self._distinctive_behavior_tokens(right)
        behavior_overlap = 0.0
        if left_behavior and right_behavior:
            behavior_overlap = len(left_behavior & right_behavior) / max(1, len(left_behavior | right_behavior))

        return max(lexical_overlap, behavior_overlap)

    def _objective_keywords(self, shared_objective: str) -> set[str]:
        """Extract meaningful keywords from the shared objective for task-fit scoring."""
        return self._objective_content_tokens(shared_objective)

    @staticmethod
    def _clamp_score(value: float) -> int:
        """Clamp floating point scores into an integer 0-100 range."""
        return max(0, min(100, int(round(value))))

    def _score_persona_grounding(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
    ) -> int:
        """Score how strongly the persona is tied to observed site evidence."""
        objective = str(persona.get("objectif") or "")
        evidence_terms = self._objective_relevant_terms(website_analysis, objective) or self._context_evidence_terms(website_analysis)
        persona_text = " ".join(self._persona_text_parts(persona)).lower()
        evidence_matches = sum(
            1 for term in evidence_terms[:20]
            if len(term) >= 4 and term in persona_text
        )
        grounding_token_matches = 0
        grounding_tokens: set[str] = set()
        for term in evidence_terms[:20]:
            grounding_tokens.update(
                token for token in re.findall(r"[a-z0-9]+", term.lower())
                if len(token) >= 4 and token not in {"create", "form", "forms", "builder", "visible", "workflow"}
            )
        if grounding_tokens:
            grounding_token_matches = len(grounding_tokens & self._normalized_tokens(persona_text))
        unsupported_hits = self._unsupported_behavior_hits(persona, website_analysis)

        score = 20.0
        if self._has_site_grounding(persona, website_analysis):
            score += 35
        score += min(25, evidence_matches * 6)
        score += min(10, grounding_token_matches * 2)
        if persona.get("actions_site"):
            score += 10
        if not unsupported_hits:
            score += 10
        else:
            score -= min(20, len(set(unsupported_hits)) * 8)
        return self._clamp_score(score)

    def _score_persona_task_fit(
        self,
        persona: Dict[str, Any],
        shared_objective: str,
    ) -> int:
        """Score how well the persona still serves the requested shared objective."""
        score = 0.0
        objective = self._normalize_objective_text(persona.get("objectif"))
        if objective == self._normalize_objective_text(shared_objective):
            score += 45
        elif not self._is_generic_objective(objective):
            score += 20

        objective_keywords = self._objective_keywords(shared_objective)
        persona_keywords = self._normalized_tokens(" ".join(self._persona_text_parts(persona)))
        if objective_keywords:
            overlap = len(objective_keywords & persona_keywords) / max(1, len(objective_keywords))
            score += overlap * 25

        if persona.get("actions_site"):
            score += 15
        if str(persona.get("motivation_principale") or "").strip():
            score += 15
        return self._clamp_score(score)

    def _score_persona_realism(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
    ) -> int:
        """Score whether the persona reads like a believable human profile."""
        score = 25.0
        if persona.get("comportements_specifiques"):
            score += 15
        if persona.get("patterns_comportement"):
            score += 10
        if persona.get("douleurs"):
            score += 10
        if str(persona.get("motivation_principale") or "").strip():
            score += 10
        if str(persona.get("general_description") or "").strip():
            score += 10
        if len(self._behavioral_dimensions(persona)) >= 3:
            score += 10
        if not self._script_like_behavior_hits(persona):
            score += 10
        if not self._persona_has_mixed_language(persona):
            score += 5
        if self._unsupported_behavior_hits(persona, website_analysis):
            score -= 20
        return self._clamp_score(score)

    def _score_persona_uniqueness(
        self,
        persona: Dict[str, Any],
        personas: List[Dict[str, Any]],
    ) -> int:
        """Score how distinct a persona is from the rest of the batch."""
        comparisons = [other for other in personas if other is not persona]
        if not comparisons:
            return 100

        max_similarity = max(self._persona_similarity_ratio(persona, other) for other in comparisons)
        score = 100 - (max_similarity * 100)
        if any(self._personas_too_similar(persona, other) for other in comparisons):
            score = min(score, 55)
        return self._clamp_score(score)

    def _attach_quality_scores(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
        shared_objective: str,
    ) -> List[Dict[str, Any]]:
        """Attach deterministic quality scores used for acceptance and display."""
        for persona in personas:
            realism = self._score_persona_realism(persona, website_analysis)
            task_fit = self._score_persona_task_fit(persona, shared_objective)
            grounding = self._score_persona_grounding(persona, website_analysis)
            uniqueness = self._score_persona_uniqueness(persona, personas)
            script_like_hits = self._script_like_behavior_hits(persona)
            scores = {
                "realism": self._clamp_score(realism - (20 if script_like_hits else 0)),
                "task_fit": task_fit,
                "grounding": grounding,
                "uniqueness": uniqueness,
            }
            overall = self._clamp_score(sum(scores.values()) / len(scores))
            persona["quality_scores"] = scores
            persona["quality_score"] = overall
            persona["quality_ready"] = (
                overall >= 70
                and realism >= 60
                and task_fit >= 65
                and grounding >= 60
                and uniqueness >= 50
                and not script_like_hits
            )
        return personas

    def _find_quality_issues(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
        shared_objective: str,
        expected_count: int | None = None,
    ) -> List[str]:
        """Run deterministic quality checks before accepting a batch."""
        issues: List[str] = []
        if not personas:
            return ["No personas were generated."]
        if expected_count is not None and len(personas) != expected_count:
            issues.append(f"Expected {expected_count} personas but received {len(personas)}.")

        self._attach_quality_scores(personas, website_analysis, shared_objective)

        generic_tokens = {
            "impulsive", "analytical", "generic", "persona", "user", "navigator",
            "comparator", "browser", "scanner", "visitor", "reviewer",
        }

        title_counts: Dict[str, int] = {}
        type_counts: Dict[str, int] = {}
        devices = set()

        for idx, persona in enumerate(personas, 1):
            title = str(persona.get("persona_title") or "").strip()
            ptype = str(persona.get("persona_type") or "").strip()
            objective = self._normalize_objective_text(persona.get("objectif"))
            device = str(persona.get("device") or "").strip().lower()
            if device:  # Only count non-empty devices
                devices.add(device)
            unsupported_hits = self._unsupported_behavior_hits(persona, website_analysis)
            script_like_hits = self._script_like_behavior_hits(persona)

            if objective != self._normalize_objective_text(shared_objective):
                issues.append(f"Persona {idx} has the wrong objective.")
            if self._is_generic_objective(objective):
                issues.append(f"Persona {idx} has a generic objective and must be regenerated.")

            if len(title.split()) <= 2 and title.lower() in generic_tokens:
                issues.append(f"Persona {idx} has an overly generic title.")

            if len(ptype.split()) <= 2 and ptype.lower() in generic_tokens:
                issues.append(f"Persona {idx} has an overly generic type.")

            if not persona.get("actions_site"):
                issues.append(f"Persona {idx} is missing site actions.")

            if self._motivation_restates_objective(
                str(persona.get("motivation_principale") or ""),
                shared_objective,
            ):
                issues.append(f"Persona {idx} has a generic motivation.")

            if not self._has_site_grounding(persona, website_analysis):
                issues.append(f"Persona {idx} is not grounded enough in site-specific context.")

            if unsupported_hits:
                issues.append(
                    f"Persona {idx} includes unsupported behavior: {', '.join(sorted(set(unsupported_hits)))}."
                )

            if script_like_hits:
                issues.append(
                    f"Persona {idx} sounds too script-like instead of persona-like."
                )

            if not (persona.get("comportements_specifiques") or persona.get("patterns_comportement")):
                issues.append(f"Persona {idx} is missing concrete behavior markers.")

            if self._persona_has_mixed_language(persona):
                issues.append(f"Persona {idx} mixes languages across its content.")
            
            # Check if device is specified
            if not device:
                issues.append(f"Persona {idx} is missing device specification.")

            quality_score = int(persona.get("quality_score") or 0)
            quality_scores = persona.get("quality_scores") or {}
            if quality_score < 70:
                issues.append(f"Persona {idx} scored too low overall ({quality_score}/100).")
            if int(quality_scores.get("task_fit", 0)) < 65:
                issues.append(f"Persona {idx} is not aligned enough with the shared task.")
            if int(quality_scores.get("grounding", 0)) < 60:
                issues.append(f"Persona {idx} is not grounded enough in site-specific context.")
            if int(quality_scores.get("uniqueness", 0)) < 50:
                issues.append(f"Persona {idx} is not behaviorally distinct enough.")

            if title:
                key = title.lower()
                title_counts[key] = title_counts.get(key, 0) + 1
            if ptype:
                key = ptype.lower()
                type_counts[key] = type_counts.get(key, 0) + 1

        if any(count > 1 for count in title_counts.values()):
            issues.append("Some persona titles are duplicated.")
        if any(count > 1 for count in type_counts.values()):
            issues.append("Some persona types are duplicated.")
        # Enhanced device diversity check: need actual variety, not just multiple non-empty values
        if self._should_expect_device_diversity(website_analysis, len(personas)):
            if len(devices) == 0:
                issues.append("No personas have device specifications.")
            elif len(devices) == 1:
                issues.append("All personas use the same device; diversify if the site supports it.")

        if len(personas) == 2:
            speeds = {str(persona.get("vitesse_navigation") or "").strip().lower() for persona in personas}
            styles = {str(persona.get("style_navigation") or "").strip().lower() for persona in personas}
            patience_values = {str(persona.get("patience_attente_sec") or "").strip().lower() for persona in personas}
            if len(speeds - {""}) < 2:
                issues.append("Two-persona batch uses the same navigation speed; make one slower/verifying and one faster/direct.")
            if len(styles - {""}) < 2:
                issues.append("Two-persona batch uses the same navigation style; make the operating styles visibly different.")
            if len(patience_values - {""}) < 2:
                issues.append("Two-persona batch uses the same patience value; give each persona a different wait tolerance.")

        for left_index in range(len(personas)):
            for right_index in range(left_index + 1, len(personas)):
                if self._personas_too_similar(personas[left_index], personas[right_index]):
                    issues.append(
                        f"Persona {left_index + 1} and Persona {right_index + 1} are too similar in wording and behavior."
                    )

        deduped: List[str] = []
        seen = set()
        for issue in issues:
            if issue not in seen:
                deduped.append(issue)
                seen.add(issue)
        return deduped

    def _refine_personas_with_llm(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
        shared_objective: str,
        num_personas: int,
        issues: List[str],
    ) -> List[Dict[str, Any]]:
        """Ask the LLM to repair a weak batch instead of accepting generic output."""
        site_context_block = self._format_site_context(website_analysis)
        issues_block = "\n".join(f"- {issue}" for issue in issues) if issues else "- Improve specificity and diversity."
        personas_json = json.dumps(personas, ensure_ascii=False, indent=2)

        refine_prompt = f"""
You are revising a batch of generated user personas.

Objective shared by all personas:
"{shared_objective}"

Site context:
{site_context_block}

The current batch has these problems:
{issues_block}

Requirements:
- Keep exactly {num_personas} personas.
- Keep the same shared objective for every persona.
- Rewrite weak personas so they are grounded in the observed site features, flows, forms, and pain points.
- Make persona_title and persona_type distinct across the batch.
- Avoid generic archetype labels like "Impulsive Navigator", "Analytical Comparator", "Generic User", or close variants unless truly justified by the site context.
- Make titles feel like believable user profiles for this product context, not adjective-only labels.
- Prefer titles that combine role, goal style, or operational context, such as "Context-Checking Form Admin" rather than "Careful User".
- Titles must sound like something a teammate could realistically call this user profile out loud, not a feature-engineered compound label like "Filter-Driven Form Finder".
- Ensure each persona has concrete `actions_site`, `exploration_fonctionnalites`, `comportements_specifiques`, and `douleurs`.
- Do not mention behaviors, tools, devices, accessibility features, tabs, shortcuts, or workflows unless they are supported by the site context above.
- If a behavior is not evidenced by the analyzed site, replace it with one that is evidenced by `key_features`, `user_actions`, `forms_and_inputs`, `user_journey`, or `user_pain_points`.
- Make the batch meaningfully diverse in browsing style, confidence threshold, quitting rule, trust signals, error-recovery style, and if plausible, device.
- Do not let multiple personas revolve around the same cue family such as status checks, version checks, project-context checks, or confirmation labels.
- Use one language consistently inside each persona. Do not mix French and English in the same persona.
- If two personas feel like rewrites of the same person, separate them by work context, risk tolerance, and decision threshold rather than just swapping synonyms.

Return valid JSON array only with the same schema.

Current personas to revise:
{personas_json}
"""

        return self._invoke_persona_batch(
            refine_prompt,
            "You are a strict UX persona editor. Rewrite low-quality persona batches into grounded, distinct, realistic personas. Return JSON array only.",
        )

    def _format_evidence_catalog(self, website_analysis: Dict[str, Any]) -> str:
        """Summarize the strongest grounded evidence for the persona prompt."""
        workflow_context = self._workflow_context(website_analysis)
        if isinstance(workflow_context, dict):
            lines: List[str] = []
            if workflow_context.get("gherkin_actions"):
                lines.append("- **Business actions:** " + "; ".join(str(v).strip() for v in workflow_context["gherkin_actions"][:5] if str(v).strip()))
            if workflow_context.get("gherkin_outcomes"):
                lines.append("- **Business outcomes:** " + "; ".join(str(v).strip() for v in workflow_context["gherkin_outcomes"][:4] if str(v).strip()))
            if workflow_context.get("navigation_labels"):
                lines.append("- **Relevant navigation:** " + "; ".join(str(v).strip() for v in workflow_context["navigation_labels"][:6] if str(v).strip()))
            if workflow_context.get("primary_actions"):
                lines.append("- **Relevant actions:** " + "; ".join(str(v).strip() for v in workflow_context["primary_actions"][:8] if str(v).strip()))
            if workflow_context.get("required_fields"):
                lines.append("- **Relevant fields:** " + "; ".join(str(v).strip() for v in workflow_context["required_fields"][:8] if str(v).strip()))
            if workflow_context.get("verification_targets"):
                lines.append("- **Verification cues:** " + "; ".join(str(v).strip() for v in workflow_context["verification_targets"][:6] if str(v).strip()))
            if lines:
                return "\n".join(lines)

        lines: List[str] = []

        for label, key, limit in [
            ("Observed features", "key_features", 8),
            ("Observed user actions", "user_actions", 8),
            ("Observed forms and inputs", "forms_and_inputs", 8),
            ("Observed pain points", "user_pain_points", 6),
        ]:
            values = website_analysis.get(key) or []
            cleaned = [str(v).strip() for v in values if str(v).strip()]
            if cleaned:
                lines.append(f"- **{label}:** " + "; ".join(cleaned[:limit]))

        journey = website_analysis.get("user_journey") or {}
        if isinstance(journey, dict):
            key_steps = [str(v).strip() for v in (journey.get("key_steps") or []) if str(v).strip()]
            if key_steps:
                lines.append("- **Observed journey steps:** " + " -> ".join(key_steps[:8]))
            entry_point = str(journey.get("entry_point") or "").strip()
            conversion_goal = str(journey.get("conversion_goal") or "").strip()
            if entry_point:
                lines.append(f"- **Entry point:** {entry_point}")
            if conversion_goal:
                lines.append(f"- **Conversion goal:** {conversion_goal}")

        segments = website_analysis.get("target_audience") or []
        segment_lines: List[str] = []
        for segment in segments[:5]:
            if isinstance(segment, dict):
                name = str(segment.get("segment") or "user").strip()
                chars = str(segment.get("characteristics") or "").strip()
                motivation = str(segment.get("motivation") or "").strip()
                goals = [str(v).strip() for v in (segment.get("goals") or []) if str(v).strip()]
                details = ". ".join(part for part in [chars, f"Motivation: {motivation}" if motivation else ""] if part)
                if goals:
                    details = (details + f". Goals: {', '.join(goals[:4])}").strip(". ")
                segment_lines.append(f"  - **{name}**: {details}".rstrip(": "))
            elif str(segment).strip():
                segment_lines.append(f"  - {str(segment).strip()}")

        if segment_lines:
            lines.append("- **Candidate user segments:**")
            lines.extend(segment_lines)

        return "\n".join(lines) if lines else "- No structured evidence available beyond the site context."

    def _format_observed_controls_catalog(self, website_analysis: Dict[str, Any]) -> str:
        """Summarize concrete buttons, links, and fields observed in crawled evidence."""
        workflow_context = self._workflow_context(website_analysis)
        if isinstance(workflow_context, dict):
            lines: List[str] = []
            seen = set()

            def add(kind: str, label: str) -> None:
                normalized = " ".join(str(label).split())
                if not normalized:
                    return
                line = f"- **{kind}**: {normalized}"
                key = line.lower()
                if key not in seen:
                    seen.add(key)
                    lines.append(line)

            for label in workflow_context.get("navigation_labels") or []:
                add("navigation", label)
            for label in workflow_context.get("primary_actions") or []:
                add("action", label)
            for label in workflow_context.get("dialog_fields") or []:
                add("field", label)
            for label in workflow_context.get("verification_targets") or []:
                add("verification", label)

            if lines:
                return "\n".join(lines[:20])

        lines: List[str] = []
        seen = set()

        def add(kind: str, label: str) -> None:
            normalized = " ".join(str(label).split())
            if not normalized:
                return
            line = f"- **{kind}**: {normalized}"
            key = line.lower()
            if key not in seen:
                seen.add(key)
                lines.append(line)

        def collect(text: str) -> None:
            if not text:
                return
            for match in re.findall(r'button\s+"([^"]+)"', text, flags=re.IGNORECASE):
                add("button", match)
            for match in re.findall(r'link\s+"([^"]+)"', text, flags=re.IGNORECASE):
                add("link", match)
            for match in re.findall(r'(?:textbox|combobox|checkbox|radio)\s+"([^"]+)"', text, flags=re.IGNORECASE):
                add("field", match)

        collect(str(website_analysis.get("llm_context") or ""))

        for page in (website_analysis.get("pages_crawled") or [])[:12]:
            if not isinstance(page, dict):
                continue
            collect(str(page.get("markdown") or ""))
            task_fields = page.get("task_fields") or []
            if isinstance(task_fields, list):
                for field in task_fields:
                    collect(str(field))

        return "\n".join(lines[:20]) if lines else "- No concrete controls were extracted from the crawl."

    def _objective_relevant_evidence_text(
        self,
        website_analysis: Dict[str, Any],
        objective: str | None = None,
    ) -> str:
        """Focus grounding checks on evidence that is relevant to the current objective."""
        workflow_context = self._workflow_context(website_analysis, objective)
        if workflow_context:
            parts: List[str] = []
            parts.extend(str(line) for line in (workflow_context.get("evidence_lines") or []) if str(line).strip())
            parts.extend(str(line) for line in (workflow_context.get("primary_actions") or []) if str(line).strip())
            parts.extend(str(line) for line in (workflow_context.get("required_fields") or []) if str(line).strip())
            parts.extend(str(line) for line in (workflow_context.get("verification_targets") or []) if str(line).strip())
            if parts:
                return "\n".join(parts).lower()

        objective_lower = str(objective or "").lower()
        pages = website_analysis.get("pages_crawled") or []
        parts: List[str] = []

        if "create" in objective_lower and "form" in objective_lower:
            for page in pages[:12]:
                if not isinstance(page, dict):
                    continue
                page_url = str(page.get("url") or "").lower()
                page_markdown = str(page.get("markdown") or "")
                task_fields = page.get("task_fields") or []
                combined = f"{page_url}\n{page_markdown}\n" + "\n".join(str(v) for v in task_fields)
                if any(marker in combined.lower() for marker in [
                    "/forms/new",
                    "create form",
                    "publish form",
                    "form name",
                    "form type",
                    "text input",
                    "paragraph input",
                    "form step",
                    "form section",
                ]):
                    parts.append(combined)

        if not parts:
            parts.append(self._site_evidence_text(website_analysis))

        return "\n".join(part for part in parts if part).lower()

    def _objective_relevant_terms(
        self,
        website_analysis: Dict[str, Any],
        objective: str | None = None,
    ) -> List[str]:
        """Extract grounded terms from evidence relevant to the current objective."""
        workflow_terms = self._workflow_grounding_terms(website_analysis, objective, limit=14)
        if workflow_terms:
            return workflow_terms

        text = self._objective_relevant_evidence_text(website_analysis, objective)
        terms: List[str] = []

        quoted = re.findall(r'"([^"]+)"', text)
        for item in quoted:
            normalized = " ".join(str(item).strip().lower().split())
            if normalized and normalized not in terms:
                terms.append(normalized)

        for phrase in [
            "create project",
            "create funding round",
            "create user",
            "upload document",
            "projects",
            "project",
            "funding rounds",
            "funding round",
            "users",
            "documents",
            "save",
            "confirm",
            "organisation",
            "application type",
            "form",
            "forms",
            "builder",
        ]:
            if phrase in text and phrase not in terms:
                terms.append(phrase)

        return terms

    def _build_persona_prompt(
        self,
        *,
        website_analysis: Dict[str, Any],
        shared_objective: str,
        num_personas: int,
        demographics_block: str,
        mode: str,
        current_personas: List[Dict[str, Any]] | None = None,
        issues: List[str] | None = None,
    ) -> str:
        """Build a draft, repair, or rescue prompt for persona generation."""
        site_context_block = self._format_site_context(website_analysis)
        evidence_block = self._format_evidence_catalog(website_analysis)
        controls_block = self._format_observed_controls_catalog(website_analysis)
        issues_block = "\n".join(f"- {issue}" for issue in (issues or []))
        current_personas_block = (
            json.dumps(current_personas, ensure_ascii=False, indent=2)
            if current_personas else "[]"
        )

        mode_instructions = {
            "draft": (
                "Generate the first high-quality batch from the evidence.\n"
                "Aim for naturally different people, not opposing stereotypes."
            ),
            "repair": (
                "Rewrite the existing batch to fix the listed quality issues.\n"
                "Keep the same count, but you may fully rewrite individual personas."
            ),
            "rescue": (
                "Start over from scratch and produce a stronger batch than the failed versions.\n"
                "Do not reuse weak labels, weak motivations, or repetitive structures from the current batch."
            ),
        }
        mode_instruction = mode_instructions.get(mode, mode_instructions["draft"])
        target_language = self._preferred_persona_language(
            shared_objective=shared_objective,
            website_analysis=website_analysis,
        )

        current_batch_section = ""
        if current_personas:
            current_batch_section = (
                "\nCurrent batch to improve:\n"
                f"{current_personas_block}\n"
            )

        quality_section = ""
        if issues:
            quality_section = (
                "\nKnown quality issues to fix:\n"
                f"{issues_block}\n"
            )

        subject_label = self._workflow_subject_label(website_analysis, shared_objective).title()
        prompt_examples = f"""
Good phrasing examples:
- "Looks for confirmation cues before committing to edits."
- "Avoids deep navigation unless the current path clearly supports the task."
- "Uses the visible {subject_label.lower()} workflow cues to stay in the right workflow."
- "Treats ambiguous required details as a risk because fixing the wrong setup would create follow-up work."

Good title examples:
- "Methodical {subject_label} Planner"
- "Deadline-Driven {subject_label} Operator"
- "Completion-Focused {subject_label} Coordinator"
"""
        if "create" in shared_objective.lower() and "form" in shared_objective.lower():
            prompt_examples = """
Good phrasing examples:
- "Uses the visible form-building cues to stay in the right workflow."
- "Looks for confirmation cues before committing to the final form action."
- "Treats ambiguous required details as a risk because fixing the wrong setup would create follow-up work."
- "Keeps attention on the visible creation fields instead of drifting into unrelated areas."

Good title examples:
- "Methodical Form Setup Lead"
- "Deadline-Driven Form Builder"
- "Completion-Focused Form Coordinator"
"""

        return f"""
You are generating UX personas for a real website experience.

Shared objective for every persona:
"{shared_objective}"

Non-negotiable rules:
- Every persona MUST keep `objectif` exactly equal to "{shared_objective}".
- Every persona MUST be grounded in the site evidence below.
- If the site context includes Gherkin business actions, `actions_site` MUST reflect those business actions in order. Do not replace a Gherkin Projects flow with Forms, Funding Round creation, Form Builder, or any adjacent workflow.
- Treat Gherkin GIVEN lines as preconditions, not user actions. For example, an already-active funding round should be linked to, not created again.
- Do not invent site capabilities, behaviors, tools, or workflows that are not supported by the evidence.
- Treat the observed controls catalog as the strongest source of truth for what the site actually exposes.
- If a behavior depends on a status, project association, preview mode, drag-and-drop, archive state, or linked-record workflow, that behavior is only allowed when the evidence clearly shows it.
- Do not invent cosmetic or convenience habits unless they are clearly supported by the evidence. Examples to avoid by default: dark mode toggling, theme switching, keyboard shortcuts, opening new tabs, or accessibility/tooling habits not mentioned in the analysis.
- Do not fall back to canned archetypes like "impulsive user", "careful user", "generic explorer", or close paraphrases.
- Personas must differ in decision style, attention focus, confidence threshold, quitting rule, friction response, route preference, trust signals, and error-recovery style.
- Across the batch, each persona must represent a clearly different operating style, not just a renamed variation of the same cautious workflow.
- For a two-persona batch, deliberately create one verification-heavy persona and one speed-oriented persona, with different patience, confidence threshold, review behavior, and response to unclear fields.
- In a two-persona batch, do not give both personas the same `patience_attente_sec`, `vitesse_navigation`, or `style_navigation`.
- If device preference is included, it must feel plausible for the site and should not be the only differentiator.
- `actions_site`, `exploration_fonctionnalites`, `comportements_specifiques`, and `douleurs` must all be concrete and specific.
- `comportements_specifiques` should mention interaction habits or reactions tied to real site elements or flows.
- Write behaviors as interpreted human tendencies, not literal click-by-click scripts.
- Prefer wording like "uses status cues to reduce uncertainty" over wording like "clicks the 'Status' filter field".
- In `patterns_comportement` and `comportements_specifiques`, avoid raw UI-control nouns such as "field", "filter field", "dropdown", "button", and "sidebar"; convert them to "cues", "context", "required details", or "completion evidence".
- Do not start behavior traits with literal QA verbs like "clicks", "opens", "selects", or "checks the field"; describe why the person trusts, hesitates, scans, commits, or recovers.
- You may mention real labels, pages, filters, or sections from the site, but translate them into decision behavior, scanning habits, trust signals, or frustration patterns.
- If the observed controls only show creation fields like form name, form type, publish, and component choices, keep personas centered on those visible controls rather than inventing hidden status or project-link mechanics.
- Do not confuse page cues with the persona itself. "Looks for 'Active' status" is only acceptable if it is framed as a broader risk-reduction habit, not as a standalone UI step.
- Do not use single UI labels like "Active", "Access Denied", "Create Form", or "dark mode" as the main differentiator between personas.
- `actions_site` can remain concrete, but `patterns_comportement` and `comportements_specifiques` should feel like persona traits, not QA test steps.
- `actions_site` describes likely persona site actions, not the final executable scenario. Keep it short and avoid turning it into a full Gherkin or QA script.
- `motivation_principale` must sound like a human reason, not a restatement of the objective.
- `motivation_principale` must describe stakes, pressure, concern, or desired outcome in human terms, not just "I need to complete the task quickly."
- `nom` must be a natural human first name, distinct across the batch, and consistent with the rest of that persona's text.
- Do not reuse placeholder-style first names across personas in the same batch, and avoid defaulting to the same common pair from previous attempts.
- Do not use the pair Ethan/Liam for a two-persona batch. Choose fresh first names that fit the generated profiles.
- `persona_title` and `persona_type` should sound like grounded product-user profiles, ideally 2-5 words, and should not be built from a single personality adjective.
- `persona_title` and `persona_type` should not sound like machine-built compounds such as "Filter-Driven Form Finder" or "Context-Validating Form Manager" unless the site context makes that exact phrasing feel natural.
- Titles should sound like natural teammate shorthand for a real user profile, not like generated taxonomy labels.
- If the business flow says to use a referenced record, treat that record as context to select or link. Do not make its page the starting workflow unless the user action explicitly says to navigate there first.
- Use one consistent language across each persona.
- Write every persona entirely in {target_language}. Do not mix English and French within a persona.

Task mode:
{mode_instruction}

Site context:
{site_context_block}

Grounded evidence catalog:
{evidence_block}

Observed controls and UI elements:
{controls_block}

{demographics_block}
{quality_section}
{current_batch_section}
Generate exactly {num_personas} personas.
Before writing the JSON, internally ensure the batch spans distinct persona modes such as compliance-heavy verification, speed-first execution, recovery-oriented caution, broad exploration, or routine low-friction completion. Only use modes that are plausible from the site evidence, and do not repeat the same mode twice.

Schema:
[
  {{
    "id": "persona_1",
    "nom": "Distinct human first name only",
    "objectif": "{shared_objective}",
    "description": "1-3 sentences tying the person to how they behave on this site.",
    "persona_title": "Short specific title, unique in batch, grounded in role/goal/context rather than a generic trait label.",
    "persona_type": "Short natural-language profile label, unique in batch, grounded in real usage style.",
    "general_description": "A richer description linked to the person's name and behavior.",
    "behavioral_profile": {{
      "summary": "Concise behavioral summary.",
      "navigation_pattern": "How they move through the site.",
      "decision_style": "How they decide.",
      "exploration_depth": "How deeply they inspect before acting.",
      "friction_tolerance": "How they react to confusion, delays, blockers, or dense information.",
      "attention_style": "What they notice first and what they ignore.",
      "exit_behavior": "When and why they stop or leave.",
      "risk_appetite": "How bold or cautious they are.",
      "patience_pattern": "How they behave while waiting or scanning.",
      "quitting_rule": "Specific threshold for abandoning the task.",
      "detail_focus": "Which details they verify most carefully.",
      "confidence_threshold": "What they need before feeling ready to continue."
    }},
    "device": "mobile or desktop",
    "vitesse_navigation": "lente, moyenne, or rapide",
    "style_navigation": "prudent, direct, verification-first, or impulsif",
    "patience_attente_sec": 8,
    "tolerance_erreurs": "faible, normale, or haute",
    "actions_site": ["3-5 concrete site actions in likely order"],
    "patterns_comportement": ["2-4 interpreted behavior patterns, not literal UI clicks"],
    "exploration_fonctionnalites": ["2-4 concrete features, pages, or flows they would inspect"],
    "comportements_specifiques": ["2-4 concrete habits/reactions tied to the site, phrased like persona traits rather than test instructions"],
    "motivation_principale": "Human motivation for pursuing the objective on this site",
    "douleurs": ["2-4 plausible frustrations grounded in the site evidence"]
  }}
]

Good phrasing examples:
{prompt_examples.strip()}

Avoid this kind of phrasing:
- "Clicks the 'Status' filter field."
- "Taps 'Form Type' before checking project name."
- "Opens the Edit button immediately."
- "Looks for 'Access Denied' before creating a form."
- "Toggles dark mode to reduce eye strain."
- "I need to finish this task fast."

Avoid title patterns like:
- "Careful User"
- "Logic-Driven Admin"
- "Fast Operator"

Return valid JSON array only.
"""

    def _invoke_persona_batch(self, prompt: str, system_instruction: str) -> List[Dict[str, Any]]:
        """Invoke the model and parse a JSON persona batch."""
        with langfuse_observation(
            "persona_generator.invoke_batch",
            as_type="generation",
            model=getattr(self.llm, "model_name", None) or self.provider,
            input={
                "system_chars": len(system_instruction),
                "prompt_chars": len(prompt),
            },
            metadata={"provider": self.provider},
        ) as gen_obs:
            response = self.llm.invoke(
                [
                    SystemMessage(content=system_instruction),
                    HumanMessage(content=prompt),
                ]
            )
            raw_content = self._response_content_to_text(response.content)
            record_generation_usage(
                gen_obs,
                response,
                provider=self.provider,
                model=getattr(self.llm, "model_name", None) or "",
                output=self._preview_llm_text(raw_content),
            )

        try:
            return self._extract_json_array(raw_content)
        except ValueError as first_error:
            repaired_text = self._repair_json_like_text(str(raw_content))
            try:
                return self._extract_json_array(repaired_text)
            except ValueError as repair_error:
                try:
                    return self._repair_persona_batch_with_llm(str(raw_content), system_instruction)
                except ValueError as llm_repair_error:
                    preview = self._preview_llm_text(raw_content)
                    raise ValueError(
                        f"{first_error}. JSON repair failed: {repair_error}. "
                        f"LLM repair failed: {llm_repair_error}. "
                        f"Raw LLM response preview: {preview or '<empty>'}"
                    ) from llm_repair_error

    def _polish_personas_with_llm(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
        shared_objective: str,
    ) -> List[Dict[str, Any]]:
        """Polish titles and behavior phrasing without changing the grounded substance."""
        if not personas:
            return personas
        if self.provider == "groq" or os.getenv("SKIP_PERSONA_POLISH", "").strip().lower() in {"1", "true", "yes", "on"}:
            return personas

        site_context_block = self._format_site_context(website_analysis)
        evidence_block = self._format_evidence_catalog(website_analysis)
        personas_json = json.dumps(personas, ensure_ascii=False, indent=2)
        target_language = self._preferred_persona_language(
            shared_objective=shared_objective,
            website_analysis=website_analysis,
        )

        prompt = f"""
You are polishing a batch of UX personas for presentation quality.

Shared objective:
"{shared_objective}"

Site context:
{site_context_block}

Grounded evidence:
{evidence_block}

Current personas:
{personas_json}

Instructions:
- Keep the same number of personas.
- Keep `objectif`, core meaning, and site grounding intact.
- Rewrite `persona_title` and `persona_type` so they sound like grounded product-user profiles, not generic trait labels.
- Rewrite `comportements_specifiques` and `patterns_comportement` so they sound like human tendencies, not literal interface instructions.
- Keep references to real site cues when helpful, but translate them into decision behavior and operating style.
- Do not invent new capabilities or unsupported workflows.
- Use one language consistently inside each persona.
- Rewrite every persona entirely in {target_language}. If a persona currently mixes French and English, convert the whole persona into {target_language}.
- Separate personas that feel too close to each other in wording, confidence threshold, and operating style.
- Preserve valid JSON schema and all required fields.

Good behavior phrasing:
- "Uses status cues to lower uncertainty before acting."
- "Acts quickly when the path appears operationally safe."
- "Cross-checks context before committing to creation."

Avoid:
- "Clicks 'Create Form' immediately."
- "Looks for 'active' status cues."
- "Precision-Driven Operator"
- "Fast Operator"

Return JSON array only.
"""

        try:
            polished = self._invoke_persona_batch(
                prompt,
                (
                    "You are a UX persona copy editor. Improve wording quality while preserving grounding and structure. "
                    "Return JSON array only."
                ),
            )
            return self._validate_personas(
                polished,
                shared_objective=shared_objective,
                website_analysis=website_analysis,
                source=personas[0].get("generation_source", "llm"),
            )
        except Exception:
            return personas

    def _llm_generate_personas(
        self,
        *,
        website_analysis: Dict[str, Any],
        shared_objective: str,
        num_personas: int,
        demographics_block: str,
    ) -> List[Dict[str, Any]]:
        """Run an LLM-first draft -> repair -> rescue pipeline."""
        prompt = self._build_persona_prompt(
            website_analysis=website_analysis,
            shared_objective=shared_objective,
            num_personas=num_personas,
            demographics_block=demographics_block,
            mode="draft",
        )
        personas = self._invoke_persona_batch(
            prompt,
            (
                "You are a UX research expert who creates grounded, realistic user personas. "
                "Produce diverse personas that feel like different people interacting with the same real site. "
                "Return JSON array only."
            ),
        )

        personas = self._validate_personas(
            personas,
            shared_objective=shared_objective,
            website_analysis=website_analysis,
            source="llm",
        )
        personas = self._polish_personas_with_llm(personas, website_analysis, shared_objective)
        
        # Apply language sanitization to fix any mixed-language personas
        target_language = self._preferred_persona_language(
            shared_objective=shared_objective,
            website_analysis=website_analysis,
        )
        personas = self._sanitize_mixed_language_personas(personas, target_language)
        personas = self._repair_personas_for_quality_issues(
            personas,
            website_analysis,
            shared_objective,
        )
        personas = self._deduplicate_persona_labels(personas)
        issues = self._find_quality_issues(
            personas,
            website_analysis,
            shared_objective,
            expected_count=num_personas,
        )
        if not issues:
            return personas

        print("âš ï¸ Persona batch needs refinement:")
        for issue in issues:
            print(f"   - {issue}")

        if all(self._is_soft_quality_issue(issue) for issue in issues):
            print("   Remaining persona issues are soft warnings; keeping the LLM-authored batch.")
            return personas

        repair_prompt = self._build_persona_prompt(
            website_analysis=website_analysis,
            shared_objective=shared_objective,
            num_personas=num_personas,
            demographics_block=demographics_block,
            mode="repair",
            current_personas=personas,
            issues=issues,
        )
        personas = self._invoke_persona_batch(
            repair_prompt,
            (
                "You are a strict UX persona editor. Rewrite weak persona batches into grounded, distinct, realistic personas. "
                "Return JSON array only."
            ),
        )
        personas = self._validate_personas(
            personas,
            shared_objective=shared_objective,
            website_analysis=website_analysis,
            source="llm_refined",
        )
        personas = self._polish_personas_with_llm(personas, website_analysis, shared_objective)
        
        # Apply language sanitization again after polish
        target_language_2 = self._preferred_persona_language(
            shared_objective=shared_objective,
            website_analysis=website_analysis,
        )
        personas = self._sanitize_mixed_language_personas(personas, target_language_2)
        personas = self._repair_personas_for_quality_issues(
            personas,
            website_analysis,
            shared_objective,
        )
        personas = self._deduplicate_persona_labels(personas)
        remaining_issues = self._find_quality_issues(
            personas,
            website_analysis,
            shared_objective,
            expected_count=num_personas,
        )
        if not remaining_issues:
            return personas

        print("Warning: refined batch still weak; asking the LLM to regenerate from scratch.")
        for issue in remaining_issues:
            print(f"   - {issue}")
        if all(self._is_soft_quality_issue(issue) for issue in remaining_issues):
            print("   Remaining refined issues are soft warnings; keeping the refined LLM-authored batch.")
            return personas

        rescue_prompt = self._build_persona_prompt(
            website_analysis=website_analysis,
            shared_objective=shared_objective,
            num_personas=num_personas,
            demographics_block=demographics_block,
            mode="rescue",
            current_personas=personas,
            issues=remaining_issues,
        )
        personas = self._invoke_persona_batch(
            rescue_prompt,
            (
                "You are a senior UX persona strategist. Start over and produce a stronger batch of grounded personas than the failed attempts. "
                "Return JSON array only."
            ),
        )
        personas = self._validate_personas(
            personas,
            shared_objective=shared_objective,
            website_analysis=website_analysis,
            source="llm_rescue",
        )
        personas = self._polish_personas_with_llm(personas, website_analysis, shared_objective)
        
        # Apply language sanitization one final time
        target_language_3 = self._preferred_persona_language(
            shared_objective=shared_objective,
            website_analysis=website_analysis,
        )
        personas = self._sanitize_mixed_language_personas(personas, target_language_3)
        personas = self._repair_personas_for_quality_issues(
            personas,
            website_analysis,
            shared_objective,
        )
        return self._deduplicate_persona_labels(personas)

    def _finalize_personas(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Attach stable IDs and normalize final display fields."""
        timestamp = int(time.time() * 1000)
        for i, persona in enumerate(personas, 1):
            persona["id"] = f"persona_{timestamp}_{i}_{str(uuid.uuid4())[:8]}"

            behavioral_profile = persona.get("behavioral_profile") or {}
            if not isinstance(behavioral_profile, dict):
                behavioral_profile = {"summary": str(behavioral_profile)}
            persona["behavioral_profile"] = behavioral_profile

            persona_title = str(
                persona.get("persona_title")
                or persona.get("persona_type")
                or behavioral_profile.get("summary")
                or "LLM-generated persona"
            ).strip()
            persona["persona_title"] = persona_title

            persona_type = str(
                persona.get("persona_type")
                or behavioral_profile.get("summary")
                or persona_title
            ).strip()
            persona["persona_type"] = persona_type

            if persona.get("generation_source") not in {"llm", "llm_refined", "llm_rescue", "llm_expanded"}:
                persona["generation_source"] = "llm"
            persona["website_domain"] = website_analysis.get("domain")
            persona["website_url"] = website_analysis.get("url")
            persona["index"] = i
        return self._rebalance_devices_if_supported(personas, website_analysis)

    def _repair_personas_for_quality_issues(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
        shared_objective: str,
    ) -> List[Dict[str, Any]]:
        """Apply deterministic cleanup before giving up on an otherwise usable batch."""
        repaired: List[Dict[str, Any]] = []
        target_language = self._preferred_persona_language(
            shared_objective=shared_objective,
            website_analysis=website_analysis,
        )

        for idx, persona in enumerate(personas, 1):
            normalized = self._ensure_persona_shape(
                persona,
                shared_objective=shared_objective,
                website_analysis=website_analysis,
                index=idx,
                source=str(persona.get("generation_source") or "llm_rescue"),
            )
            normalized = self._sanitize_persona_content(normalized, website_analysis)
            normalized = self._ensure_concrete_behavior_markers(normalized, website_analysis, shared_objective)
            if not normalized.get("actions_site") or not self._has_site_grounding(normalized, website_analysis):
                normalized = self._enrich_persona_grounding(normalized, website_analysis, shared_objective)
            normalized = self._ensure_concrete_behavior_markers(normalized, website_analysis, shared_objective)
            if self._persona_has_mixed_language(normalized):
                normalized = self._sanitize_mixed_language_personas([normalized], target_language)[0]
            repaired.append(normalized)
        repaired = self._ensure_two_persona_contrast(repaired)
        repaired = self._diversify_persona_behaviors(repaired, website_analysis, shared_objective)
        repaired = self._remove_script_like_behavior_copy(repaired, website_analysis, shared_objective)
        repaired = self._rebalance_devices_if_supported(repaired, website_analysis)
        return self._deduplicate_persona_labels(repaired)

    def _remove_script_like_behavior_copy(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
        shared_objective: str,
    ) -> List[Dict[str, Any]]:
        """Last deterministic pass that converts QA-step phrasing into persona traits."""
        controls = self._grounding_control_phrases(website_analysis, shared_objective, limit=8)
        safe_controls = [self._humanized_control_cue(control) for control in controls] or ["visible workflow cues"]
        cleaned: List[Dict[str, Any]] = []

        for idx, persona in enumerate(personas, 1):
            updated = deepcopy(persona)
            if not self._script_like_behavior_hits(updated):
                cleaned.append(updated)
                continue

            style = str(updated.get("style_navigation") or "").strip().lower()
            speed = str(updated.get("vitesse_navigation") or "").strip().lower()
            anchor = safe_controls[min(idx - 1, len(safe_controls) - 1)]
            secondary = safe_controls[idx % len(safe_controls)] if len(safe_controls) > 1 else "required setup cues"
            outcome = safe_controls[(idx + 1) % len(safe_controls)] if len(safe_controls) > 2 else "saved-record evidence"

            if "prudent" in style or "verification" in style or speed in {"lente", "lent"}:
                specifics = [
                    f"Uses {anchor} to reduce uncertainty before committing.",
                    f"Cross-checks {secondary} when the workflow context feels ambiguous.",
                    f"Waits for {outcome} before treating the task as complete.",
                ]
                patterns = [
                    "Slows down around required details and acts only when the current context feels coherent.",
                    "Prefers a short verification pass over correcting avoidable setup mistakes later.",
                ]
            elif "direct" in style or "impulsif" in style or speed == "rapide":
                specifics = [
                    f"Uses {anchor} as the first good-enough signal to keep moving.",
                    f"Treats {secondary} as sufficient once it matches the current goal.",
                    f"Looks for {outcome} only after the main save path is complete.",
                ]
                patterns = [
                    "Moves quickly through familiar admin flows and only slows when progress is blocked.",
                    "Accepts a lightweight verification signal when the saved outcome is visible.",
                ]
            else:
                specifics = [
                    f"Uses {anchor} to stay oriented in the workflow.",
                    f"Checks {secondary} once before committing.",
                    f"Looks for {outcome} as the completion signal.",
                ]
                patterns = [
                    "Balances speed with enough context checking to avoid obvious mistakes.",
                    "Recovers by returning to the clearest workflow cue rather than exploring unrelated areas.",
                ]

            updated["comportements_specifiques"] = specifics
            updated["patterns_comportement"] = patterns
            cleaned.append(updated)

        return cleaned

    @staticmethod
    def _ensure_two_persona_contrast(personas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize behavior scalars when a two-persona LLM batch collapses to identical values."""
        if len(personas) != 2:
            return personas

        repaired = [deepcopy(persona) for persona in personas]
        speeds = {str(persona.get("vitesse_navigation") or "").strip().lower() for persona in repaired}
        styles = {str(persona.get("style_navigation") or "").strip().lower() for persona in repaired}
        patience = {str(persona.get("patience_attente_sec") or "").strip().lower() for persona in repaired}

        if len(speeds - {""}) < 2:
            repaired[0]["vitesse_navigation"] = "lente"
            repaired[1]["vitesse_navigation"] = "rapide"
        if len(styles - {""}) < 2:
            repaired[0]["style_navigation"] = "verification-first"
            repaired[1]["style_navigation"] = "direct"
        if len(patience - {""}) < 2:
            repaired[0]["patience_attente_sec"] = 30
            repaired[1]["patience_attente_sec"] = 8

        if not repaired[0].get("tolerance_erreurs"):
            repaired[0]["tolerance_erreurs"] = "faible"
        if not repaired[1].get("tolerance_erreurs"):
            repaired[1]["tolerance_erreurs"] = "normale"
        return repaired

    def _diversify_persona_behaviors(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
        shared_objective: str,
    ) -> List[Dict[str, Any]]:
        """Rewrite key behaviors so personas are clearly different in the UI."""
        diversified: List[Dict[str, Any]] = []
        used_specifics: set[str] = set()
        controls = self._grounding_control_phrases(website_analysis, shared_objective, limit=8)

        for idx, persona in enumerate(personas, 1):
            updated = deepcopy(persona)
            vitesse = str(updated.get("vitesse_navigation") or "").strip().lower()
            style = str(updated.get("style_navigation") or "").strip().lower()
            device = str(updated.get("device") or "").strip().lower()

            anchor = controls[min(idx - 1, len(controls) - 1)] if controls else "visible workflow cues"
            secondary = controls[(idx) % len(controls)] if len(controls) > 1 else "visible required details"
            tertiary = controls[(idx + 1) % len(controls)] if len(controls) > 2 else "the visible final action"

            if "prudent" in style or vitesse in {"lente", "lent"}:
                style_candidates = [
                    f"Rechecks {secondary} before committing to the next visible action.",
                    f"Uses {anchor} as a trust signal before moving deeper into the workflow.",
                    f"Delays the final step until {tertiary} feels fully consistent with the expected outcome.",
                ]
            elif "impulsif" in style or vitesse == "rapide":
                style_candidates = [
                    f"Uses the shortest visible path once {anchor} points clearly toward the next step.",
                    f"Moves on as soon as {secondary} looks good enough to continue.",
                    f"Commits quickly when {tertiary} appears, rather than revisiting earlier details.",
                ]
            else:
                style_candidates = [
                    f"Checks {secondary} once before using the next visible action.",
                    f"Uses {anchor} to stay oriented when more than one visible path appears.",
                    f"Looks for one clear signal before moving into {tertiary}.",
                ]

            if device == "mobile":
                style_candidates.append("Prefers the clearest single path instead of scanning every visible control on a smaller screen.")
            elif device == "desktop":
                if "impulsif" in style or vitesse == "rapide":
                    style_candidates.append("Uses the wider workspace to spot the fastest workable route without pausing on every nearby control.")
                else:
                    style_candidates.append("Uses the wider workspace to compare nearby cues before committing.")

            diversified_specifics: List[str] = []
            for item in style_candidates:
                normalized = " ".join(item.lower().split())
                if normalized in used_specifics:
                    continue
                diversified_specifics.append(item)
                used_specifics.add(normalized)
                if len(diversified_specifics) >= 3:
                    break

            updated["comportements_specifiques"] = diversified_specifics[:3]
            diversified.append(self._align_persona_name_references(self._neutralize_gendered_pronouns(updated)))

        return diversified

    def _expand_persona_batch(
        self,
        personas: List[Dict[str, Any]],
        website_analysis: Dict[str, Any],
        shared_objective: str,
        expected_count: int,
    ) -> List[Dict[str, Any]]:
        """Ask the LLM to expand an undersized batch instead of fabricating personas locally."""
        if len(personas) >= expected_count or not personas:
            return personas

        current_json = json.dumps(personas, ensure_ascii=False, indent=2)
        prompt = f"""
The previous LLM response produced only {len(personas)} valid personas, but the requested batch size is {expected_count}.

Use the existing personas as seeds, reason from the same site evidence, and return a complete batch of exactly {expected_count} personas.
Keep any already valid personas if they are useful, but add or rewrite personas so every person has a distinct name, title, decision style, confidence threshold, and error response.

Shared objective:
"{shared_objective}"

Site context:
{self._format_site_context(website_analysis)}

Grounded evidence:
{self._format_evidence_catalog(website_analysis)}

Observed controls:
{self._format_observed_controls_catalog(website_analysis)}

Current valid personas:
{current_json}

{self._persona_json_contract(expected_count)}
Return valid JSON array only.
"""
        expanded = self._invoke_persona_batch(
            prompt,
            (
                "You are a senior UX persona strategist expanding an undersized batch. "
                "Use reasoning from the supplied site evidence and return JSON array only."
            ),
        )
        expanded = self._validate_personas(
            expanded,
            shared_objective=shared_objective,
            website_analysis=website_analysis,
            source="llm_expanded",
        )
        expanded = self._repair_personas_for_quality_issues(expanded, website_analysis, shared_objective)
        issues = self._find_quality_issues(
            expanded,
            website_analysis,
            shared_objective,
            expected_count=expected_count,
        )
        hard_issues = [issue for issue in issues if not self._is_soft_quality_issue(issue)]
        if hard_issues:
            raise ValueError("LLM expansion failed quality checks: " + "; ".join(hard_issues))
        return expanded[:expected_count]

    def _build_deterministic_persona_batch(
        self,
        website_analysis: Dict[str, Any],
        expected_count: int,
        shared_objective: str,
    ) -> List[Dict[str, Any]]:
        """Create a grounded fallback batch directly from observed controls when LLM output fails."""
        controls = self._grounding_control_phrases(website_analysis, shared_objective, limit=10)
        workflow_context = self._workflow_context(website_analysis, shared_objective)
        business_actions = [
            str(action).strip()
            for action in ((workflow_context.get("gherkin_actions") or []) if isinstance(workflow_context, dict) else [])
            if str(action).strip()
        ]
        workflow_focus = business_actions[:5] or controls[:5] or ["visible workflow cues"]
        subject_label = self._workflow_subject_label(website_analysis, shared_objective).title()
        subject_lower = subject_label.lower()
        variants = [
            (
                f"Methodical {subject_label} Planner",
                f"Moves carefully through the visible {subject_lower} flow and confirms required details before continuing.",
                f"Wants the initial {subject_lower} setup to be clear enough that it will not need avoidable rework.",
                "lente",
                "prudent",
                28,
                "normale",
            ),
            (
                f"Fast {subject_label} Finisher",
                f"Uses the visible {subject_lower} workflow cues to keep moving and only pauses when a required detail blocks progress.",
                f"Needs to finish the {subject_lower} work efficiently without losing track of the main flow.",
                "rapide",
                "impulsif",
                8,
                "faible",
            ),
            (
                f"Completion-Ready {subject_label} Builder",
                f"Builds toward the final visible {subject_lower} action and checks for completion cues before committing.",
                f"Wants confidence that the {subject_lower} work is ready before publishing or handing it off.",
                "moyenne",
                "prudent",
                18,
                "haute",
            ),
        ]
        personas: List[Dict[str, Any]] = []
        for idx in range(expected_count):
            title, behavior, motivation, vitesse, style, patience, tolerance = variants[idx % len(variants)]
            persona_name = self._default_persona_name(
                idx + 1,
                website_analysis=website_analysis,
                shared_objective=shared_objective,
            )
            actions = [
                f"Starts from {workflow_focus[0]} when it is visible.",
                f"Uses {workflow_focus[1] if len(workflow_focus) > 1 else 'visible required details'} to understand the next decision.",
                f"Moves through {workflow_focus[2] if len(workflow_focus) > 2 else f'the visible {subject_lower} controls'} once the setup feels clear.",
                f"Treats {workflow_focus[3] if len(workflow_focus) > 3 else 'the final visible action'} as the point where the flow should feel complete.",
            ]
            persona = {
                "id": f"persona_{idx + 1}",
                "nom": persona_name,
                "objectif": shared_objective,
                "description": behavior,
                "persona_title": title,
                "persona_type": title,
                "general_description": f"{persona_name} stays oriented around {workflow_focus[0]} and nearby cues while working toward {shared_objective}.",
                "behavioral_profile": {
                    "summary": behavior,
                    "navigation_pattern": f"Uses {workflow_focus[0]} as the anchor for the {subject_lower} flow.",
                    "decision_style": f"Relies on {workflow_focus[1] if len(workflow_focus) > 1 else 'visible cues'} before committing.",
                    "exploration_depth": f"Stays close to the visible {subject_lower} path rather than exploring unrelated areas.",
                    "friction_tolerance": "Slows down when a required detail or completion cue is unclear.",
                    "attention_style": f"Notices {workflow_focus[1] if len(workflow_focus) > 1 else 'required details'} before optional controls.",
                    "exit_behavior": f"Stops when the visible {subject_lower} path no longer supports the objective.",
                    "risk_appetite": "Moderate; acts when the visible controls feel trustworthy.",
                    "patience_pattern": "Keeps scanning nearby cues before trying a different route.",
                    "quitting_rule": f"Leaves the flow if the visible {subject_lower} path no longer progresses.",
                    "detail_focus": workflow_focus[1] if len(workflow_focus) > 1 else "visible required details",
                    "confidence_threshold": workflow_focus[-1] if workflow_focus else "visible completion cues",
                },
                "device": "desktop",
                "vitesse_navigation": vitesse,
                "style_navigation": style,
                "patience_attente_sec": patience,
                "tolerance_erreurs": tolerance,
                "actions_site": actions,
                "patterns_comportement": [behavior],
                "exploration_fonctionnalites": workflow_focus[:3],
                "comportements_specifiques": [
                    f"Uses {workflow_focus[0]} as a stable cue for staying in the right workflow.",
                    f"Rechecks {workflow_focus[1] if len(workflow_focus) > 1 else 'visible details'} before moving to the next visible action.",
                ],
                "motivation_principale": motivation,
                "douleurs": [
                    "Gets frustrated when the visible flow does not make the next step obvious.",
                    "Loses confidence when required details are unclear or scattered.",
                ],
            }
            personas.append(
                self._ensure_persona_shape(
                    persona,
                    shared_objective=shared_objective,
                    website_analysis=website_analysis,
                    index=idx + 1,
                    source="deterministic_fallback",
                )
            )

        personas = self._repair_personas_for_quality_issues(personas, website_analysis, shared_objective)
        self._attach_quality_scores(personas, website_analysis, shared_objective)
        return personas[:expected_count]

    def generate(
        self,
        website_analysis: Dict[str, Any],
        num_personas: int = 20,
        include_extremes: bool = True,
        demographics_config: Dict[str, Any] | None = None,
        global_objective: str | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate personas based on website analysis.

        Args:
            website_analysis: Website analysis from WebsiteAnalyzer
            num_personas: Number of personas to generate (default: 3)
            include_extremes: Include extreme personas (impatient/patient) if True
            demographics_config: Optional demographic constraints from test configuration
            global_objective: The main objective all personas should share

        Returns:
            List of persona dictionaries
        """
        print(f"\nGenerating {num_personas} personas for {website_analysis.get('domain', 'website')}...")
        if global_objective:
            print(f"All personas will share objective: {global_objective}")

        shared_objective = self._normalize_objective_text(global_objective)
        if not shared_objective:
            shared_objective = self._infer_objective_from_site_analysis(website_analysis)
        if self._is_generic_objective(shared_objective):
            raise ValueError(
                "Persona generation requires a specific user objective. "
                "The current objective is too generic or could not be inferred from site analysis."
            )
        demographics_block = self._format_demographic_constraints(demographics_config)

        print("🤖 Calling LLM for persona generation...")

        _run_span = start_run_span(
            "persona_generation",
            input={
                "num_personas": num_personas,
                "objective": shared_objective,
                "domain": website_analysis.get("domain"),
            },
            metadata={"provider": self.provider},
        )
        _trace_attrs = langfuse_trace_attributes(
            name="Persona Generation",
            session_id=str(website_analysis.get("domain") or website_analysis.get("url") or "persona-gen"),
            tags=["persona-tester", "persona-generation", self.provider],
            metadata={"provider": self.provider, "num_personas": num_personas},
        )
        _trace_attrs.__enter__()
        try:
            personas = self._llm_generate_personas(
                website_analysis=website_analysis,
                shared_objective=shared_objective,
                num_personas=num_personas,
                demographics_block=demographics_block,
            )
            personas = self._repair_personas_for_quality_issues(
                personas,
                website_analysis,
                shared_objective,
            )
            personas = self._expand_persona_batch(
                personas,
                website_analysis,
                shared_objective,
                num_personas,
            )
            personas = self._replace_repeated_default_names(
                personas,
                website_analysis,
                shared_objective,
            )

            for i, persona in enumerate(personas):
                if self._normalize_objective_text(persona.get("objectif")) != shared_objective:
                    print(f"⚠️  Persona {i+1} had wrong objective: '{persona.get('objectif')}'")
                    print(f"   Fixing to: '{shared_objective}'")
                    persona["objectif"] = shared_objective

            final_issues = self._find_quality_issues(
                personas,
                website_analysis,
                shared_objective,
                expected_count=num_personas,
            )
            if final_issues:
                hard_issues = [issue for issue in final_issues if not self._is_soft_quality_issue(issue)]
                if hard_issues:
                    raise ValueError("Final persona batch still failed quality checks: " + "; ".join(hard_issues))
                print("⚠️  Accepting persona batch with soft quality warnings:")
                for issue in final_issues:
                    print(f"   - {issue}")

            self._attach_quality_scores(personas, website_analysis, shared_objective)
            finalized = self._finalize_personas(personas, website_analysis)
            score_current_run(
                success=True,
                status="success",
                metadata={"personas": len(finalized)},
            )
            return finalized

        except Exception as e:
            print(f"❌ Persona generation failed: {e}")
            score_current_run(success=False, status="error")
            if self._allow_deterministic_persona_fallback():
                return self._generate_fallback_personas(
                    website_analysis,
                    num_personas,
                    shared_objective,
                    demographics_config=demographics_config,
                    failure_reason=str(e),
                )

            raise RuntimeError(
                "LLM persona generation failed and deterministic persona fallback is disabled. "
                "No personas were generated because this run requires LLM-authored personas. "
                "Use a model/provider that returns valid JSON without content filtering, or set "
                "ALLOW_DETERMINISTIC_PERSONA_FALLBACK=true to re-enable local fallback personas."
            ) from e
        finally:
            try:
                _trace_attrs.__exit__(None, None, None)
            except Exception:
                pass
            _run_span.end()
            langfuse_flush()

    def _validate_personas(
        self,
        personas: List[Dict[str, Any]],
        shared_objective: str,
        website_analysis: Dict[str, Any],
        source: str = "llm",
    ) -> List[Dict[str, Any]]:
        """Validate and normalize persona data."""
        valid_personas = []
        for idx, p in enumerate(personas, 1):
            if not isinstance(p, dict):
                continue
            valid_personas.append(
                self._ensure_persona_shape(
                    p,
                    shared_objective=shared_objective,
                    website_analysis=website_analysis,
                    index=idx,
                    source=source,
                )
            )

        return valid_personas

    @staticmethod
    def _normalize_persona_name(name: str) -> str:
        """Strip role labels from persona names so the UI shows only the name."""
        import re

        cleaned = name.strip()
        cleaned = re.split(r"\s*[â€“â€”-]\s*", cleaned, maxsplit=1)[0].strip()
        cleaned = re.sub(r"\s+(?:Navigateur|Acheteur|Client|Voyageur)\b.*$", "", cleaned, flags=re.IGNORECASE).strip()
        return cleaned or name.strip()

    def _generate_fallback_personas(
        self,
        website_analysis: Dict[str, Any],
        num_personas: int,
        shared_objective: str,
        demographics_config: Dict[str, Any] | None = None,
        failure_reason: str = "",
    ) -> List[Dict[str, Any]]:
        """Final rescue path when the main LLM persona flow fails."""
        if "content_filter" in str(failure_reason).lower():
            print(
                "LLM persona generation was blocked by provider content filtering; "
                "using deterministic persona fallback from crawled workflow evidence."
            )
            personas = self._build_deterministic_persona_batch(
                website_analysis=website_analysis,
                expected_count=num_personas,
                shared_objective=shared_objective,
            )
            return self._finalize_personas(personas, website_analysis)

        print("⚠️  Main persona flow failed; attempting a final LLM-only rescue.")
        demographics_block = self._format_demographic_constraints(demographics_config)
        rescue_prompts = [
            self._build_persona_prompt(
                website_analysis=website_analysis,
                shared_objective=shared_objective,
                num_personas=num_personas,
                demographics_block=demographics_block,
                mode="rescue",
            ),
            f"""
The previous persona generation pipeline failed. Regenerate from scratch using LLM reasoning from the evidence below.

Shared objective, exactly:
"{shared_objective}"

Site context:
{self._format_site_context(website_analysis)}

Grounded evidence:
{self._format_evidence_catalog(website_analysis)}

Observed controls:
{self._format_observed_controls_catalog(website_analysis)}

{demographics_block}

Reason about the user differences internally, then output only the final JSON.
{self._persona_json_contract(num_personas)}
Return valid JSON array only.
""",
        ]
        last_error = ""
        for attempt, prompt in enumerate(rescue_prompts, 1):
            try:
                print(f"   LLM-only rescue attempt {attempt}/{len(rescue_prompts)}...")
                if last_error:
                    prompt = f"{prompt}\n\nPrevious failure to avoid:\n{last_error}\n"
                personas = self._invoke_persona_batch(
                    prompt,
                    (
                        "You are a senior UX persona strategist. The previous generation pipeline failed. "
                        "Produce the best possible grounded persona batch from the provided site evidence only. "
                        "Return JSON array only."
                    ),
                )
                personas = self._validate_personas(
                    personas,
                    shared_objective=shared_objective,
                    website_analysis=website_analysis,
                    source="llm_rescue",
                )
                personas = self._expand_persona_batch(
                    personas,
                    website_analysis,
                    shared_objective,
                    num_personas,
                )
                for persona in personas:
                    persona["objectif"] = shared_objective
                personas = self._repair_personas_for_quality_issues(
                    personas,
                    website_analysis,
                    shared_objective,
                )
                final_issues = self._find_quality_issues(
                    personas,
                    website_analysis,
                    shared_objective,
                    expected_count=num_personas,
                )
                if final_issues:
                    hard_issues = [issue for issue in final_issues if not self._is_soft_quality_issue(issue)]
                    if hard_issues:
                        personas = self._refine_personas_with_llm(
                            personas,
                            website_analysis,
                            shared_objective,
                            num_personas,
                            hard_issues,
                        )
                        personas = self._validate_personas(
                            personas,
                            shared_objective=shared_objective,
                            website_analysis=website_analysis,
                            source="llm_rescue",
                        )
                        personas = self._repair_personas_for_quality_issues(
                            personas,
                            website_analysis,
                            shared_objective,
                        )
                        final_issues = self._find_quality_issues(
                            personas,
                            website_analysis,
                            shared_objective,
                            expected_count=num_personas,
                        )
                        hard_issues = [issue for issue in final_issues if not self._is_soft_quality_issue(issue)]
                        if hard_issues:
                            raise ValueError("; ".join(hard_issues))
                    print("⚠️  Final rescue produced personas with soft quality warnings:")
                    for issue in final_issues:
                        print(f"   - {issue}")
                return self._finalize_personas(personas, website_analysis)
            except Exception as rescue_error:
                last_error = str(rescue_error)
                print(f"❌ LLM-only rescue attempt {attempt} failed: {rescue_error}")

        print(
            "LLM rescue unavailable; using deterministic persona fallback "
            "from crawled workflow evidence."
        )
        if last_error:
            print(f"   Last LLM error: {last_error}")

        personas = self._build_deterministic_persona_batch(
            website_analysis=website_analysis,
            expected_count=num_personas,
            shared_objective=shared_objective,
        )
        return self._finalize_personas(personas, website_analysis)

    def save_personas(self, personas: List[Dict[str, Any]], output_dir: str = "personas") -> None:
        """Save personas to individual JSON files."""
        os.makedirs(output_dir, exist_ok=True)

        for persona in personas:
            filename = f"{persona.get('id', 'persona')}.json"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(persona, f, indent=2, ensure_ascii=False)

            print(f"âœ… Saved: {filepath}")

    def print_personas(self, personas: List[Dict[str, Any]]) -> None:
        """Print personas in readable format."""
        print("\n" + "=" * 80)
        print("Generated Personas")
        print("=" * 80 + "\n")

        for i, persona in enumerate(personas, 1):
            print(f"[Persona {i}/{len(personas)}]")
            print(f"  ID: {persona.get('id')}")
            print(f"  Name: {persona.get('nom')}")
            print(f"  Objective: {persona.get('objectif')}")
            print(f"  Persona type: {persona.get('persona_type', 'unspecified')}")
            profile = persona.get('behavioral_profile', {}) if isinstance(persona.get('behavioral_profile', {}), dict) else {}
            if profile:
                print(f"  Behavioral summary: {profile.get('summary', 'n/a')}")
            print(f"  Device: {persona.get('device')} | Speed: {persona.get('vitesse_navigation', 'n/a')}")
            print(f"  Price sense: {persona.get('sensibilite_prix', 'n/a')} | Tolerance: {persona.get('tolerance_erreurs', 'n/a')}")
            print(f"  Patience: {persona.get('patience_attente_sec', 'n/a')}s")

            if persona.get("comportements_specifiques"):
                print(f"  Behaviors:")
                for behavior in persona.get("comportements_specifiques", [])[:3]:
                    print(f"    â€¢ {behavior}")

            print()

        print("=" * 80 + "\n")
