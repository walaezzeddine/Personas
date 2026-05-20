"""
PersonaActionPlanner - LLM 3
Generates a persona-trait-weighted action plan for a specific persona + site pair.

Pipeline position
-----------------
    WebsiteAnalyzer  →  PersonaGenerator  →  **PersonaActionPlanner**  →  (user review/edit)  →  PlaywrightTestAgent

Input  : a single persona dict + the website analysis (incl. `llm_context`)
Output : {
    "persona_id":  "...",
    "objectif":    "...",
    "actions":     ["Step 1 ...", "Step 2 ...", ...],
    "rationale":   "Why this plan fits the persona's traits (shown to the user, not persisted).",
    "model":       "qwen2",
    "provider":    "ollama"
}

Design notes
------------
- The planner DOES NOT persist anything. The frontend shows `actions` to the user,
  who accepts or edits them, then saves via the existing `PUT /api/personas/{id}/actions`
  endpoint. This keeps the user firmly in the loop.
- The prompt aggressively maps persona traits → concrete action-level behaviors
  (hesitation, impulsivity, retries, price-comparison, etc.) so the generated plan
  actually differs between personas that share the same objective.
- Grounded in the real site: actions reference features/forms/flows detected by
  WebsiteAnalyzer (via `llm_context`). No inventing UI that doesn't exist.
"""

import os
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv
import logging

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)


# Hard cap on actions per plan — keeps downstream Playwright scripts tractable.
_MAX_ACTIONS = 18
_MIN_ACTIONS = 4


class PersonaActionPlanner:
    """
    Generates a persona-specific, site-grounded action plan that feeds the
    Playwright script generator.
    """

    def __init__(
        self,
        provider: str = "ollama",
        model: Optional[str] = None,
        temperature: float = 0.5,
    ):
        self.provider = provider
        self.temperature = temperature
        self.llm = self._init_llm(provider, model)
        # Record what we actually ended up using, for the response payload.
        self.model_name = getattr(self.llm, "model_name", None) or getattr(self.llm, "model", None) or model or "unknown"

    # ──────────────────────────────────────────────────────────────────────
    # LLM init — same pattern as the other agents, Ollama is the default here
    # ──────────────────────────────────────────────────────────────────────

    def _init_llm(self, provider: str, model: Optional[str]) -> ChatOpenAI:
        if provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            default_model = os.getenv("OLLAMA_MODEL", "qwen2")  # qwen2/mistral/neural-chat are free
            return ChatOpenAI(
                model=model or default_model,
                base_url=base_url,
                api_key="ollama",
                temperature=self.temperature,
                max_tokens=2000,
            )
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not set in .env")
            return ChatGoogleGenerativeAI(
                model=model or "gemini-1.5-flash",
                google_api_key=api_key,
                temperature=self.temperature,
                max_output_tokens=2000,
            )
        if provider == "github":
            api_key = os.getenv("GITHUB_TOKEN")
            if not api_key:
                raise ValueError("GITHUB_TOKEN not set in .env")
            return ChatOpenAI(
                model=model or "gpt-4o-mini",
                base_url="https://models.github.ai/inference",
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=2000,
            )
        if provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not set in .env")
            return ChatOpenAI(
                model=model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=2000,
            )
        # openai default
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set in .env")
        base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or "https://api.openai.com/v1"
        return ChatOpenAI(
            model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=base_url,
            api_key=api_key,
            temperature=self.temperature,
            max_tokens=2000,
        )

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def _generate_fallback_actions(self, persona: Dict, objective: str) -> Dict:
        """
        Fallback action plan when LLM fails (graceful degradation).
        """
        persona_name = persona.get("name", "User")
        persona_traits = persona.get("traits", [])
        
        trait_words = " ".join([t.lower() for t in persona_traits[:3]])
        
        fallback_actions = self._adapt_actions_to_persona(
            self._generic_site_actions({}, ""),
            persona,
            {},
            "",
        )
        
        return {
            "persona_id": persona.get("id"),
            "objectif": objective,
            "actions": fallback_actions,
            "rationale": f"Fallback actions for {persona_name} ({trait_words}). Site-specific refinement requires LLM.",
            "model": "fallback",
            "provider": "fallback",
            "target_url": "",
        }

    def plan(
        self,
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
        start_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate a trait-weighted action plan for the given persona.
        """
        persona_id = persona.get("id", "unknown")
        objectif = persona.get("objectif") or "Use the website"
        target_url = start_url or persona.get("website_url") or website_analysis.get("url", "")

        site_block = self._format_site_block(website_analysis)
        persona_block = self._format_persona_block(persona)
        behavior_hints = self._behavior_hints(persona)

        prompt = f"""
You are generating the step-by-step **action plan** a specific persona would follow on a specific website to achieve their objective.

# TARGET SITE
URL: {target_url}

{site_block}

# PERSONA
{persona_block}

## How the persona's traits translate to navigation behavior
{behavior_hints}

# OBJECTIVE
The persona wants to: "{objectif}"

# YOUR TASK
Produce a JSON object with EXACTLY this shape:

{{
  "actions": [
    "Each item is ONE high-level, user-visible step this persona would take.",
    "Write in the imperative, ~8-18 words per step.",
    "Include trait-driven micro-behaviors (hesitation, re-reading, comparing, retrying, abandoning) as separate steps when they materially change navigation.",
    "Use real workflow cues from the SITE CONTEXT without assuming one fixed UI path."
  ],
  "rationale": "2-4 sentences explaining why these steps fit THIS persona's traits. Will be shown to the human reviewer."
}}

# HARD RULES
1. Between {_MIN_ACTIONS} and {_MAX_ACTIONS} steps.
2. First action MUST describe arriving at the site (e.g. "Open {target_url}" or "Land on the homepage").
3. Last action MUST describe the success or abandon outcome (e.g. "Submit the booking and verify confirmation" OR "Give up after two failed attempts").
4. Every step must be something a real user could do from the visible site state.
5. Do NOT invent features that aren't suggested by the SITE CONTEXT.
6. Two personas with the SAME objective but DIFFERENT traits must produce VISIBLY DIFFERENT plans — impulsivity, patience, price-sensitivity, and device MUST shape the steps.
7. Do NOT hardcode waits, retry counts, page titles, selectors, or exact labels unless the SITE CONTEXT clearly supports them.
8. Avoid brittle instructions such as "hover", "refresh", or "check the page title" unless the evidence strongly requires them.
9. Return ONLY the JSON object. No prose, no code fences.
"""

        prompt = prompt.replace("impulsivity, patience, price-sensitivity, and device", "action-directness, patience, price-sensitivity, and device")

        messages = [
            SystemMessage(content=(
                "You are a UX testing expert who writes realistic, trait-driven "
                "action plans for synthetic personas. You always return strict JSON. "
                "The plans are consumed downstream by a Playwright script generator, "
                "so steps must be concrete, ordered, and grounded in the real site."
            )),
            HumanMessage(content=prompt),
        ]

        try:
            response = self.llm.invoke(messages)
            response_text = response.content if hasattr(response, "content") else str(response)
            payload = self._extract_json_object(response_text)

            actions = self._sanitize_actions(payload.get("actions", []), website_analysis, target_url)
            quality_issues = self._action_quality_issues(actions, website_analysis)
            if quality_issues:
                actions = self._grounded_site_actions(website_analysis, target_url)
            actions = self._adapt_actions_to_persona(actions, persona, website_analysis, target_url)
            rationale = str(payload.get("rationale", "")).strip() or self._fallback_rationale(persona)

            return {
                "persona_id": persona_id,
                "objectif": objectif,
                "actions": actions,
                "rationale": rationale,
                "provider": self.provider,
                "model": self.model_name,
                "target_url": target_url,
            }
        except Exception as e:
            logger.warning(f"❌ Action planning failed: {e}")
            logger.warning(f"⚠️  Using fallback action plan for {persona.get('name', 'Unknown')}...")
            fallback = self._generate_fallback_actions(persona, objectif)
            fallback["target_url"] = target_url
            return fallback

    # ──────────────────────────────────────────────────────────────────────
    # Prompt building blocks
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _format_site_block(website_analysis: Dict[str, Any]) -> str:
        if not website_analysis:
            return "# SITE CONTEXT\n(No analysis available.)"
        llm_ctx = website_analysis.get("llm_context")
        if isinstance(llm_ctx, str) and llm_ctx.strip():
            return "# SITE CONTEXT\n" + llm_ctx.strip()[:4000]
        # Compact fallback from structured fields.
        lines = ["# SITE CONTEXT"]
        for key in ("site_type", "primary_purpose", "industry", "navigation_patterns"):
            val = website_analysis.get(key)
            if val:
                lines.append(f"- **{key}**: {val}")
        for plural_key in ("key_features", "user_actions", "forms_and_inputs", "user_pain_points"):
            items = website_analysis.get(plural_key) or []
            if items:
                lines.append(f"- **{plural_key}**:")
                for item in items[:6]:
                    lines.append(f"  - {item}")
        journey = website_analysis.get("user_journey") or {}
        if isinstance(journey, dict) and journey.get("key_steps"):
            lines.append("- **typical journey**: " + " → ".join(str(s) for s in journey["key_steps"][:6]))
        return "\n".join(lines)

    @staticmethod
    def _format_persona_block(persona: Dict[str, Any]) -> str:
        name = persona.get("nom") or persona.get("name") or "Persona"
        style_raw = str(persona.get("style_navigation", "normal") or "normal").strip().lower()
        if "impulsif" in style_raw or "impulsive" in style_raw:
            style_display = "direct, low-friction"
        elif "prudent" in style_raw or "careful" in style_raw:
            style_display = "verification-first"
        else:
            style_display = "balanced"
        lines = [
            f"**Name:** {name}",
            f"**Persona type:** {persona.get('persona_type', 'unspecified')}",
            f"**Device:** {persona.get('device', 'desktop')}",
            f"**Navigation speed:** {persona.get('vitesse_navigation', 'normale')}",
            f"**Navigation style:** {style_display}",
            f"**Error tolerance:** {persona.get('tolerance_erreurs', 'normale')}",
            f"**Patience (seconds before giving up on a wait):** {persona.get('patience_attente_sec', 15)}",
        ]
        if persona.get("description"):
            lines.append(f"**Description:** {persona['description']}")
        if persona.get("motivation_principale"):
            lines.append(f"**Motivation:** {persona['motivation_principale']}")
        pains = persona.get("douleurs") or []
        if pains:
            lines.append("**Known pain points:** " + "; ".join(str(p) for p in pains[:4]))
        behaviors = persona.get("comportements_specifiques") or []
        if behaviors:
            lines.append("**Specific behaviors:** " + "; ".join(str(b) for b in behaviors[:4]))
        patterns = persona.get("patterns_comportement") or []
        if patterns:
            lines.append("**Behavior patterns:** " + "; ".join(str(p) for p in patterns[:4]))
        creds = persona.get("credentials") or {}
        if creds.get("username") and creds.get("password"):
            lines.append(f"**Login credentials (use EXACTLY):** username=`{creds['username']}`, password=`{creds['password']}`")
        return "\n".join(lines)

    @staticmethod
    def _behavior_hints(persona: Dict[str, Any]) -> str:
        """
        Turn persona traits into explicit behavior directives so the LLM can't
        ignore them. This is the lever that makes two personas with the same
        objective produce different plans.
        """
        hints: List[str] = []

        vitesse = str(persona.get("vitesse_navigation", "")).lower()
        if vitesse == "lente":
            hints.append("- **Slow**: scrolls the whole page before deciding; reads labels; adds a 'pause and re-read' step where a normal user wouldn't.")
        elif vitesse == "rapide":
            hints.append("- **Fast**: skips long scroll, clicks the first viable option, no re-reading.")
        else:
            hints.append("- **Normal speed**: scans above the fold, clicks with brief consideration.")

        style = str(persona.get("style_navigation", "")).lower()
        if "impulsif" in style or "impulsive" in style:
            hints.append("- **Direct action style**: commits to the first acceptable option; skips comparison/review steps.")
        elif "prudent" in style or "careful" in style:
            hints.append("- **Verification-first style**: compares alternatives, reads details before acting, and adds explicit confirmation steps.")

        patience = persona.get("patience_attente_sec")
        try:
            patience_val = int(patience) if patience is not None else 15
        except (TypeError, ValueError):
            patience_val = 15
        if patience_val <= 6:
            hints.append(f"- **Low patience ({patience_val}s)**: if a page/action feels slow, persona abandons or retries once — encode that explicitly as an action.")
        elif patience_val >= 20:
            hints.append(f"- **High patience ({patience_val}s)**: will wait, retry multiple times, and try a different path before giving up.")

        prix = str(persona.get("sensibilite_prix", "")).lower()
        if "haute" in prix or "high" in prix:
            hints.append("- **Price-sensitive**: opens pricing/filter/sort, compares at least two prices, picks the cheapest matching option.")
        elif "faible" in prix or "low" in prix:
            hints.append("- **Price-insensitive**: ignores price; picks based on features or the first-match.")

        erreurs = str(persona.get("tolerance_erreurs", "")).lower()
        if "faible" in erreurs or "low" in erreurs:
            hints.append("- **Low error tolerance**: on the first failure, ABANDON as the final step.")
        elif "haute" in erreurs or "high" in erreurs:
            hints.append("- **High error tolerance**: retries with a different input/selector; tries at least one alternative path.")

        device = str(persona.get("device", "")).lower()
        if device == "mobile":
            hints.append("- **Mobile**: prefers scrolling and tapping over hovering; expects compact navigation (menu toggle, bottom CTAs).")
        else:
            hints.append("- **Desktop**: expects fuller navigation and more visible context, but still adapts to the layout actually shown.")

        return "\n".join(hints) if hints else "- (no trait-specific hints available)"

    @staticmethod
    def _persona_behavior_profile(persona: Dict[str, Any]) -> Dict[str, Any]:
        """Derive stronger behavior dimensions from persona traits for action shaping."""
        vitesse = str(persona.get("vitesse_navigation", "")).lower()
        style = str(persona.get("style_navigation", "")).lower()
        tolerance = str(persona.get("tolerance_erreurs", "")).lower()
        profile_blob = " ".join(
            str(v)
            for v in (
                (persona.get("behavioral_profile") or {}).get("summary", "") if isinstance(persona.get("behavioral_profile"), dict) else persona.get("behavioral_profile", ""),
                persona.get("persona_title", ""),
                persona.get("persona_type", ""),
                persona.get("description", ""),
                " ".join(str(v) for v in persona.get("patterns_comportement", []) if v),
                " ".join(str(v) for v in persona.get("comportements_specifiques", []) if v),
                persona.get("motivation_principale", ""),
            )
        ).lower()
        try:
            patience_val = int(float(persona.get("patience_attente_sec", 15) or 15))
        except (TypeError, ValueError):
            patience_val = 15

        slow = vitesse == "lente"
        fast = vitesse == "rapide"
        careful = "prudent" in style or "careful" in style or tolerance in {"faible", "low"}
        impulsive = "impulsif" in style or "impulsive" in style
        patient = patience_val >= 18
        impatient = patience_val <= 6
        resilient = tolerance in {"haute", "high"}
        methodical = any(token in profile_blob for token in ("methodical", "planner", "recheck", "confirm", "clear enough", "rework"))
        continuity_focused = any(token in profile_blob for token in ("keep moving", "workflow continuity", "main flow", "stable cue"))
        publish_focused = any(token in profile_blob for token in ("publish-ready", "completion cues", "handing it off", "before publishing"))

        return {
            "slow": slow,
            "fast": fast,
            "careful": careful,
            "impulsive": impulsive,
            "patient": patient,
            "impatient": impatient,
            "resilient": resilient,
            "patience_seconds": patience_val,
            "methodical": methodical,
            "continuity_focused": continuity_focused,
            "publish_focused": publish_focused,
        }

    @classmethod
    def _adapt_actions_to_persona(
        cls,
        actions: List[str],
        persona: Dict[str, Any],
        website_analysis: Dict[str, Any],
        target_url: str,
    ) -> List[str]:
        """Post-process generated actions so persona behavior differences remain visible."""
        adapted = [str(action).strip() for action in actions if str(action).strip()]
        if not adapted:
            return adapted

        profile = cls._persona_behavior_profile(persona)
        evidence_text = cls._site_evidence_text(website_analysis)

        if profile["slow"] and not any("read the next visible field label" in a.lower() for a in adapted):
            insert_at = 1 if len(adapted) > 1 else len(adapted)
            adapted.insert(
                insert_at,
                "Read the next visible field label before entering information or changing the current path.",
            )

        if profile["methodical"] and not any("review the visible required fields once more" in a.lower() for a in adapted):
            adapted.insert(
                min(3, len(adapted)),
                "Review the visible required fields once more before making the next major selection.",
            )

        if profile["careful"] and not any("review the filled required fields" in a.lower() for a in adapted[:-1]):
            commit_idx = next(
                (idx for idx, text in enumerate(adapted) if any(token in text.lower() for token in ("save", "publish", "submit", "confirm"))),
                len(adapted) - 1,
            )
            adapted.insert(
                max(1, commit_idx),
                "Review the filled required fields before using the final visible action.",
            )

        if profile["patient"] and ("form" in evidence_text or "workflow" in evidence_text):
            if not any("wait for the visible state" in a.lower() for a in adapted):
                adapted.append(
                    "Wait for the visible state to settle when the workflow appears to be progressing before changing strategy."
                )

        if profile["impatient"]:
            adapted = [
                action for action in adapted
                if not any(token in action.lower() for token in ("compare", "explore", "browse several", "review multiple"))
            ] or adapted
            if not any("use the clearest next visible action" in a.lower() for a in adapted):
                adapted.insert(
                    min(2, len(adapted)),
                    "If the current path stalls, use the clearest next visible action instead of waiting for extra cues.",
                )

        if profile["fast"] and not profile["careful"]:
            adapted = [
                action for action in adapted
                if "read the next visible field label" not in action.lower()
                and "review the visible required fields once more" not in action.lower()
                and "review the filled required fields" not in action.lower()
            ] or adapted
            if not any("move to the next visible required field" in a.lower() for a in adapted):
                adapted.insert(
                    min(3, len(adapted)),
                    "Move to the next visible required field as soon as the current step looks complete.",
                )

        if profile["continuity_focused"] and not any("keep the flow on the clearest visible path" in a.lower() for a in adapted):
            adapted.insert(
                min(2, len(adapted)),
                "Keep the flow on the clearest visible path instead of opening unrelated parts of the site.",
            )

        if profile["publish_focused"] and not any("completion cue" in a.lower() for a in adapted):
            commit_idx = next(
                (idx for idx, text in enumerate(adapted) if any(token in text.lower() for token in ("save", "publish", "submit", "confirm"))),
                len(adapted),
            )
            adapted.insert(
                min(commit_idx, len(adapted)),
                "Check for one visible completion cue before using the final visible action.",
            )

        if profile["impulsive"]:
            adapted = [
                action for action in adapted
                if "double-check" not in action.lower() and "cross-check" not in action.lower()
            ] or adapted

        if profile["resilient"] and not any("recovery path" in a.lower() or "alternative visible path" in a.lower() for a in adapted):
            adapted.append("If the first visible path fails, try one alternative visible recovery path before abandoning the task.")
        elif not profile["resilient"] and not any("stop if" in a.lower() or "abandon" in a.lower() for a in adapted):
            adapted.append("Stop if the expected next visible state never becomes available after a reasonable attempt.")

        cleaned: List[str] = []
        for action in adapted:
            normalized = cls._normalize_action_text(action, website_analysis, target_url)
            if normalized and normalized not in cleaned:
                cleaned.append(normalized)
            if len(cleaned) >= _MAX_ACTIONS:
                break

        if len(cleaned) < _MIN_ACTIONS:
            cleaned.extend(
                step for step in cls._generic_site_actions(website_analysis, target_url)
                if step not in cleaned
            )
        return cleaned[:_MAX_ACTIONS]

    # ──────────────────────────────────────────────────────────────────────
    # Output parsing + sanitation
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_json_object(text: str) -> Dict[str, Any]:
        fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
        if fenced:
            try:
                return json.loads(fenced.group(1))
            except json.JSONDecodeError:
                pass
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return {"actions": [], "rationale": ""}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"actions": [], "rationale": ""}

    @staticmethod
    def _sanitize_actions(actions: Any, website_analysis: Dict[str, Any], target_url: str) -> List[str]:
        if not isinstance(actions, list):
            return PersonaActionPlanner._generic_site_actions(website_analysis, target_url)
        cleaned: List[str] = []
        for a in actions:
            if isinstance(a, str):
                s = a.strip()
            elif isinstance(a, dict):
                # Some models emit {"step": "...", ...} — recover the text.
                s = (a.get("step") or a.get("text") or a.get("action") or "").strip()
            else:
                s = str(a).strip()
            if s:
                cleaned_action = PersonaActionPlanner._normalize_action_text(s, website_analysis, target_url)
                if cleaned_action:
                    cleaned.append(cleaned_action[:280])
            if len(cleaned) >= _MAX_ACTIONS:
                break
        cleaned = list(dict.fromkeys(cleaned))
        if len(cleaned) < _MIN_ACTIONS:
            cleaned.extend(
                action
                for action in PersonaActionPlanner._generic_site_actions(website_analysis, target_url)
                if action not in cleaned
            )
        return cleaned[:_MAX_ACTIONS]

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
    def _extract_observed_controls(website_analysis: Dict[str, Any]) -> List[Dict[str, str]]:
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
                        label = re.sub(r"\s+ref=.*$", "", raw_line[2:]).strip()
                        add_control(kind, label)

        llm_context = str(website_analysis.get("llm_context") or "")
        extract_from_text(llm_context)

        structured_controls = website_analysis.get("observed_controls") or []
        if isinstance(structured_controls, list):
            for control in structured_controls:
                if isinstance(control, dict):
                    add_control(str(control.get("kind") or "control"), str(control.get("label") or ""))

        pages = website_analysis.get("pages_crawled") or []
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

        return controls[:48]

    @classmethod
    def _preferred_required_labels(cls, website_analysis: Dict[str, Any]) -> List[str]:
        labels: List[str] = []
        seen = set()

        def consider(label: str) -> None:
            normalized = " ".join(str(label or "").split()).strip()
            lowered = normalized.lower()
            if not normalized:
                return
            if any(token in lowered for token in ("filter", "search", "column", "sort")):
                return
            if lowered in seen:
                return
            seen.add(lowered)
            labels.append(normalized)

        structured_required = website_analysis.get("required_field_labels") or []
        if isinstance(structured_required, list):
            for label in structured_required:
                consider(str(label))

        for control in cls._extract_observed_controls(website_analysis):
            if control.get("kind") != "field":
                continue
            label = str(control.get("label") or "").strip()
            if "*" in label:
                consider(label)

        def rank(label: str) -> tuple[int, str]:
            lowered = label.lower()
            if "form name" in lowered or lowered.startswith("name"):
                return (0, lowered)
            if "description" in lowered:
                return (1, lowered)
            if "form type" in lowered:
                return (2, lowered)
            if "application type" in lowered or "project type" in lowered:
                return (3, lowered)
            if "type" in lowered:
                return (4, lowered)
            return (5, lowered)

        return sorted(labels, key=rank)

    @classmethod
    def _grounded_site_actions(cls, website_analysis: Dict[str, Any], target_url: str) -> List[str]:
        controls = cls._extract_observed_controls(website_analysis)
        evidence_text = cls._site_evidence_text(website_analysis)

        def find_control(kind: str, includes: List[str]) -> Optional[str]:
            for control in controls:
                label = control["label"].lower()
                if control["kind"] == kind and any(marker in label for marker in includes):
                    return control["label"]
            return None

        field_labels = cls._preferred_required_labels(website_analysis)
        form_name = next((label for label in field_labels if "form name" in label.lower()), None)
        description = next((label for label in field_labels if "description" in label.lower()), None)
        form_type = next((label for label in field_labels if "form type" in label.lower()), None)
        app_type = next((label for label in field_labels if "application type" in label.lower()), None)
        extra_type_field = next(
            (
                label for label in field_labels
                if "type" in label.lower() and label not in {form_type, app_type}
            ),
            None,
        )
        start_action = find_control("button", ["create form"]) or find_control("button", ["new form"]) or "Create Form"
        save_action = find_control("button", ["save form", "save"])
        publish_action = find_control("button", ["publish form", "publish"])
        final_action = save_action or publish_action or "the visible save or publish action"
        builder_action = (
            find_control("button", ["date picker", "text input", "paragraph input"])
            or find_control("button", ["form section"])
        )
        create_form_signals = any(
            token in evidence_text
            for token in (
                "create form",
                "form builder",
                "/forms/new",
                "form name",
                "form type",
                "save form",
                "publish form",
            )
        )

        if not form_name and create_form_signals:
            form_name = "Form Name *"
        if not description and ("description" in evidence_text or create_form_signals):
            description = "Description"
        if not form_type and create_form_signals:
            form_type = "Form Type *"
        if not app_type:
            if "application type" in evidence_text:
                app_type = "Application Type *"
            elif "project type" in evidence_text:
                app_type = "Project Type *"

        actions = [
            f"Open {target_url or 'the website'} and orient to the main workflow.",
            "Open the forms workflow using the visible navigation.",
            f"Use the visible '{start_action}' action to start a new form.",
        ]
        if form_name:
            actions.append(f"Enter a descriptive name in the '{form_name}' field.")
        if description:
            actions.append(f"Enter a short description in the '{description}' field.")
        if form_type:
            actions.append(f"Choose one of the visible options in the '{form_type}' field.")
        if app_type:
            actions.append(f"If '{app_type}' appears, choose one visible option before continuing.")
        elif extra_type_field:
            actions.append(f"If '{extra_type_field}' appears after the earlier selections, choose one visible option before continuing.")
        if builder_action:
            actions.append(f"Use the visible '{builder_action}' control to add form content.")
        elif any(token in evidence_text for token in ("text input", "paragraph input", "form section", "date picker")):
            actions.append("Use one visible builder control to add form content if the form requires it.")
        final_action_phrase = (
            final_action
            if final_action.startswith("the visible")
            else f"the visible '{final_action}' action"
        )
        actions.append(f"Use {final_action_phrase} when the required details are ready.")
        actions.append("Verify that a visible saved, published, or created-form state appears.")
        return actions[:_MAX_ACTIONS]

    @classmethod
    def _action_quality_issues(cls, actions: List[str], website_analysis: Dict[str, Any]) -> List[str]:
        observed = cls._site_evidence_text(website_analysis)
        observed_labels = {
            control["label"].strip().lower()
            for control in cls._extract_observed_controls(website_analysis)
            if str(control.get("label") or "").strip()
        }
        allowed_fallback_labels = {
            "create form",
            "save form",
            "publish form",
            "form name *",
            "description",
            "form type *",
            "application type *",
            "text input",
            "paragraph input",
            "form section",
            "form step",
            "date picker",
        }
        issues: List[str] = []
        for idx, action in enumerate(actions, 1):
            text = action.lower()
            quoted_labels = re.findall(r"['\"]([^'\"]{2,60})['\"]", action)
            for label in quoted_labels:
                label_key = label.strip().lower()
                if label_key not in observed_labels and label_key not in allowed_fallback_labels:
                    issues.append(f"Step {idx} uses unobserved label '{label}'.")
            if "sidebar" in text:
                issues.append(f"Step {idx} assumes a sidebar-specific path instead of visible navigation.")
            if "bottom navigation" in text or "bottom navigation bar" in text:
                issues.append(f"Step {idx} assumes bottom navigation that was not grounded for this flow.")
            if "icon" in text and "icon" not in observed:
                issues.append(f"Step {idx} assumes an icon-specific control that was not observed.")
            if "dashboard" in text and "dashboard" not in observed:
                issues.append(f"Step {idx} assumes a dashboard that was not observed.")
            if "module" in text and "module" not in observed:
                issues.append(f"Step {idx} assumes a module label that was not observed.")
            if "preview" in text:
                issues.append(f"Step {idx} depends on preview, which is too brittle for this flow.")
            if "draft" in text and "draft" not in observed:
                issues.append(f"Step {idx} depends on draft state, which was not observed.")
            if "status column" in text or ("status" in text and "publish" in text and "saved" not in text):
                issues.append(f"Step {idx} depends on status-based UI details that were not grounded for this flow.")
            if "project type" in text or "project association" in text:
                issues.append(f"Step {idx} refers to project-specific fields that were not grounded for this flow.")
            if "under the form type section" in text or "form type section" in text:
                issues.append(f"Step {idx} assumes a layout section that was not observed.")
            if "form builder description" in text or ("form builder" in text and "description" in text):
                issues.append(f"Step {idx} is reading builder copy instead of using observed controls.")
            if "publish form" in text and any(
                token in text for token in ("confirm current path", "supports goal", "before finalizing")
            ):
                issues.append(f"Step {idx} uses publish as a checkpoint instead of the final action.")
            if "publish form" in text and idx < len(actions) - 1 and "verify" not in actions[-1].lower():
                issues.append(f"Step {idx} uses publish as a waypoint instead of the final action.")
            if "relevant option" in text or "relevant navigation path" in text:
                issues.append(f"Step {idx} still contains placeholder wording.")
            if "enter the relevant option as the form name" in text:
                issues.append(f"Step {idx} is malformed for the form-name field.")
            if "description under:" in text or "read the description" in text:
                issues.append(f"Step {idx} is reading UI copy instead of following the visible task flow.")
            if "give up after two failed attempts to publish" in text:
                issues.append(f"Step {idx} treats publish failure as the main branching logic, which is not grounded.")
            if re.search(r"\bselect ['\"]?application['\"]? form type\b", text):
                issues.append(f"Step {idx} hardcodes a form-type option that was not grounded.")
            if "create new form" in text and "create new form" not in observed and "create form" in observed:
                issues.append(f"Step {idx} uses an unobserved creation label.")
        return issues

    @staticmethod
    def _normalize_action_text(text: str, website_analysis: Dict[str, Any], target_url: str) -> str:
        normalized = " ".join(text.split())
        evidence_text = PersonaActionPlanner._site_evidence_text(website_analysis)
        observed_labels = {
            control["label"].strip().lower()
            for control in PersonaActionPlanner._extract_observed_controls(website_analysis)
            if str(control.get("label") or "").strip()
        }
        allowed_fallback_labels = {
            "create form",
            "save form",
            "publish form",
            "form name *",
            "description",
            "form type *",
            "application type *",
            "text input",
            "paragraph input",
            "form section",
            "form step",
            "date picker",
        }
        normalized = re.sub(r"https?://\S+", target_url or "the website", normalized)
        normalized = re.sub(r"^\d+[.)]\s*", "", normalized)

        quoted = re.findall(r"['\"]([^'\"]{2,60})['\"]", normalized)
        for item in quoted:
            label_key = item.strip().lower()
            if label_key not in observed_labels and label_key not in allowed_fallback_labels and label_key not in evidence_text:
                normalized = normalized.replace(f"'{item}'", "the relevant option")
                normalized = normalized.replace(f'"{item}"', "the relevant option")

        lowered = normalized.lower().rstrip(".")
        rewrites = [
            (r"^open .+$", f"Open {target_url or 'the website'} and orient to the main workflow."),
            (r"^hover over .+$", "Open the visible navigation path that leads toward the objective."),
            (r"^wait \d+ seconds?.*$", "Pause briefly for the next state to appear before deciding how to continue."),
            (r"^if no .+retry$", "If the expected next state does not appear, try one visible recovery path."),
            (r"^verify .+page title.+$", "Confirm the expected result from the visible workflow state."),
            (r"^give up if .+\d+ seconds?.*$", "Stop if the expected path never becomes available after a reasonable attempt."),
        ]
        for pattern, replacement in rewrites:
            if re.match(pattern, lowered):
                normalized = replacement
                break

        normalized = re.sub(r"\bhover\b", "open", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\brefresh\b", "use a visible recovery path", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bpage title\b", "visible page state", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bwait \d+ seconds?\b", "wait briefly", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bforms dashboard\b", "forms workflow", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bforms module\b", "forms workflow", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bsidebar menu\b", "visible navigation", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bsidebar navigation\b", "visible navigation", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bbottom navigation bar\b", "visible navigation", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bbottom navigation\b", "visible navigation", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\btop navigation\b", "visible navigation", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bcreate new form\b", "Create Form", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bread the description under: ['\"]?form builder['\"]? before proceeding\b", "Open the forms workflow and continue with the visible create-form path", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bpreview the form\b", "check the visible confirmation state", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\btap ['\"]preview['\"] button to validate layout before finalizing\b", "Use the visible save or publish action when the required details are ready", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bverify form status shows ['\"]?draft['\"]? after saving\b", "Verify that a visible saved or published state appears.", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\benter the relevant option as the form name\b", "Enter a descriptive form name in the visible name field", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\benter a form name to orient themselves in the workflow\b", "Enter a descriptive form name in the visible form name field", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bselect the relevant option from the form type options\b", "Choose one visible option in the form type field", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bselect the visible option from the type dropdown to match workflow needs\b", "Choose one visible option in the next required type field", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bselect a project type from the dropdown menu\b", "Choose one visible option in the next required type field", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bverify the project type is correctly assigned before continuing\b", "Continue only after the visible required selection is complete", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bclick ['\"]publish form['\"] to confirm current path supports goal\b", "Use the visible save or publish action when the required details are ready", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bgive up after two failed attempts to publish due to ui instability\b", "Stop if the expected next visible state never becomes available after a reasonable attempt", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\btap the relevant option\b", "Use the visible next action", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\brelevant option\b", "visible option", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bthe visible the visible\b", "the visible", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bin the the visible\b", "in the visible", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bUse the visible visible\b", "Use the visible", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if normalized and not normalized.endswith("."):
            normalized += "."
        return normalized

    @staticmethod
    def _generic_site_actions(website_analysis: Dict[str, Any], target_url: str) -> List[str]:
        grounded = PersonaActionPlanner._grounded_site_actions(website_analysis, target_url)
        if grounded:
            return grounded[:_MAX_ACTIONS]
        actions = [
            f"Open {target_url or 'the website'} and identify the clearest path toward the objective.",
            "Use the main navigation or most visible entry point related to the task.",
            "Review the current workflow cues before entering or changing information.",
            "Complete the primary task flow using the visible form or action path.",
            "Confirm that the expected result appears in the current interface state.",
        ]
        features = website_analysis.get("key_features") or []
        if isinstance(features, list) and features:
            feature = str(features[0]).strip()
            if feature:
                actions[1] = f"Use the navigation or workflow area related to {feature}."
        return actions

    @staticmethod
    def _fallback_rationale(persona: Dict[str, Any]) -> str:
        name = persona.get("nom") or persona.get("name") or "this persona"
        vitesse = persona.get("vitesse_navigation", "normal")
        style = persona.get("style_navigation", "normal")
        return (
            f"Plan tuned to {name}'s profile: {vitesse} navigation speed and "
            f"{style} decision style drive the step granularity and retry policy."
        )
