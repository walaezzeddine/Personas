"""
action_executor.py
==================
Static helpers that translate the LLM's ReAct output into concrete Playwright
tool invocations.  Covers output sanitisation, ACTION/ACTION_INPUT parsing,
and credential coercion on auth pages.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional


class ActionExecutor:
    """Stateless helpers for parsing LLM action output and coercing inputs."""

    _DYNAMIC_PREVIEW_PATTERNS = (
        r"\b\d{1,2}:\d{2}(?::\d{2})?\b",
        r"\b\d{4}-\d{2}-\d{2}[t\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?z?\b",
        r"\bstep\s+\d+(?:/\d+)?\b",
    )

    # ──────────────────────────────────────────────────────────────────
    # ReAct output sanitisation
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _sanitize_react_output(text: str) -> str:
        """Drop non-ReAct garbage lines once structured output begins."""
        if not isinstance(text, str):
            return str(text)

        text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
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

    # ──────────────────────────────────────────────────────────────────
    # ACTION / ACTION_INPUT parsing
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_first_action(
        ai_text: str,
        tool_names: List[str],
    ) -> "tuple[Optional[str], Dict[str, Any]]":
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

    # ──────────────────────────────────────────────────────────────────
    # Credential coercion on auth pages
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _coerce_auth_text(
        action_input: Dict[str, Any],
        credentials: Dict[str, str],
        auth_surface_active: bool,
    ) -> Dict[str, Any]:
        """
        Keep navigation LLM-driven, but force exact credentials whenever the
        agent types on an auth page.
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

        normalized_text = text.strip().lower()

        if normalized_text == "__persona_password__":
            desired = password
        elif normalized_text == "__persona_username__":
            desired = username
        elif "pass" in hint:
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

    # ──────────────────────────────────────────────────────────────────
    # Loop / anti-repeat detection helpers
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _stable_result_state_key(text: str) -> str:
        """Normalize observations so repeated-click guards ignore volatile annotations."""
        stable = str(text or "").lower()
        for pattern in ActionExecutor._DYNAMIC_PREVIEW_PATTERNS:
            stable = re.sub(pattern, "", stable, flags=re.IGNORECASE)
        stable = re.sub(r"\s+", " ", stable).strip()
        return stable[:1200]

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
            previews.append(
                str(
                    step.get("result_state_key")
                    or ActionExecutor._stable_result_state_key(str(step.get("result_preview") or ""))
                ).strip()
            )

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

        list_like = [ActionExecutor._looks_like_collection_url(url) for url in urls]
        create_like = [ActionExecutor._looks_like_creation_url(url) for url in urls]
        oscillates = (
            list_like[0] and create_like[1] and list_like[2] and create_like[3]
        ) or (
            create_like[0] and list_like[1] and create_like[2] and list_like[3]
        )
        return oscillates

    @staticmethod
    def _url_path(url: str) -> str:
        value = str(url or "").strip().lower()
        value = re.sub(r"^https?://[^/]+", "", value)
        value = value.split("?", 1)[0].split("#", 1)[0].rstrip("/")
        return value or "/"

    @staticmethod
    def _looks_like_creation_url(url: str) -> bool:
        path = ActionExecutor._url_path(url)
        return bool(re.search(r"/(?:new|create|builder|edit)(?:/|$)", path))

    @staticmethod
    def _looks_like_collection_url(url: str) -> bool:
        path = ActionExecutor._url_path(url)
        if ActionExecutor._looks_like_creation_url(path):
            return False
        parts = [part for part in path.split("/") if part]
        if not parts:
            return False
        leaf = parts[-1]
        if re.fullmatch(r"[0-9a-f-]{8,}", leaf):
            return False
        return bool(re.fullmatch(r"[a-z0-9-]+s", leaf) or leaf in {"home", "dashboard", "list"})

    @staticmethod
    def _looks_like_detail_url(url: str) -> bool:
        path = ActionExecutor._url_path(url)
        if ActionExecutor._looks_like_creation_url(path):
            return False
        parts = [part for part in path.split("/") if part]
        if len(parts) < 2:
            return False
        leaf = parts[-1]
        previous = parts[-2]
        return bool(
            re.fullmatch(r"[0-9a-f-]{8,}", leaf)
            or previous in {"view", "detail", "details", "edit"}
            or (re.fullmatch(r"[a-z0-9-]+s", previous) and not ActionExecutor._looks_like_collection_url(path))
        )
