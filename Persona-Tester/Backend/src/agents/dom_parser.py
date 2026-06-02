"""
dom_parser.py
=============
Static/class methods that parse or interpret raw DOM snapshots into structured
data.  All methods are pure (no side-effects) and work solely on text strings
that represent MCP Playwright snapshot output.
"""
from __future__ import annotations

import re
from typing import Dict, List


class DOMParser:
    """Collection of static helpers that analyse MCP snapshot text."""

    SCENARIO_TEXT_EXPECTATION_LABELS = (
        ("form_name", ("form name",)),
        ("project_name", ("project name",)),
        ("description", ("description",)),
    )
    SCENARIO_OPTION_EXPECTATION_LABELS = (
        ("form_type", ("form type",)),
        ("application_type", ("application type",)),
        ("organisation_type", ("organisation type", "organization type")),
        ("funding_round", ("funding round",)),
        ("frequency", ("frequency",)),
        ("mr_type", ("m&r type", "m r type")),
    )

    # ──────────────────────────────────────────────────────────────────
    # Primitive extraction helpers
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _compact_label(value: str, limit: int = 140) -> str:
        """Normalize labels extracted from raw/repr snapshots and cap noisy captures."""
        label = str(value or "").replace("\\n", "\n").splitlines()[0]
        label = " ".join(label.split()).strip()
        if len(label) > limit:
            label = label[: limit - 15].rstrip() + "...(truncated)"
        return label

    @staticmethod
    def _extract_page_url(text: str) -> str:
        """Extract the current page URL from observation text when present."""
        if not text:
            return ""
        match = re.search(r'(?:Page URL:|^URL:)\s*(\S+)', text, flags=re.IGNORECASE | re.MULTILINE)
        return DOMParser._compact_label(match.group(1), limit=240) if match else ""

    @staticmethod
    def _extract_page_title(text: str) -> str:
        """Extract the current page title from observation text when present."""
        if not text:
            return ""
        match = re.search(r'(?:Page Title:|^Title:)\s*(.+)$', text, flags=re.IGNORECASE | re.MULTILINE)
        return DOMParser._compact_label(match.group(1)) if match else ""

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
                label = DOMParser._compact_label(str(match))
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
    def _extract_data_grid_rows(text: str, limit: int = 5) -> List[str]:
        """Extract compact visible row text from table/data-grid snapshots."""
        if not text:
            return []

        rows: List[str] = []
        lines = text.splitlines()
        row_pattern = re.compile(
            r'(?:row|tr)\s+"?([^"\[]*)"?[^\n]*(?:\[ref=e\d+\]|ref=e\d+)?',
            flags=re.IGNORECASE,
        )
        child_pattern = re.compile(
            r'(?:gridcell|cell|columnheader|button|link|menuitem)\s+"([^"]+)"',
            flags=re.IGNORECASE,
        )

        for idx, line in enumerate(lines):
            if len(rows) >= limit:
                break
            row_match = row_pattern.search(line)
            if not row_match:
                continue
            base_indent = len(line) - len(line.lstrip())
            parts: List[str] = []
            row_label = DOMParser._compact_label(row_match.group(1), limit=220)
            if row_label and row_label.lower() not in {"row", "table row"}:
                parts.append(row_label)
            for child_line in lines[idx + 1: idx + 18]:
                child_indent = len(child_line) - len(child_line.lstrip())
                if child_indent <= base_indent:
                    break
                child_match = child_pattern.search(child_line)
                if child_match:
                    value = DOMParser._compact_label(child_match.group(1), limit=120)
                    if value and value not in parts:
                        parts.append(value)
            row_text = " | ".join(parts)
            if row_text and row_text not in rows:
                rows.append(row_text)

        return rows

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
    def _extract_option_refs_from_text(text: str) -> "set[str]":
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

    # ──────────────────────────────────────────────────────────────────
    # Classification / detection helpers
    # ──────────────────────────────────────────────────────────────────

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
    def _looks_like_publish_label(label: str) -> bool:
        """Detect finish/commit actions that should be gated when the builder is incomplete."""
        normalized = str(label or "").strip().lower()
        if not normalized:
            return False
        return any(token in normalized for token in ("publish", "save", "submit", "create"))

    @staticmethod
    def _observation_is_option_only(text: str) -> bool:
        """Detect when the current observation is mostly an open option list, not the full form."""
        if not text:
            return False

        has_options = bool(DOMParser._extract_visible_options(text))
        has_controls = bool(DOMParser._extract_visible_form_controls(text))
        has_required = bool(DOMParser._extract_required_form_field_labels(text))
        return has_options and not has_controls and not has_required

    # ──────────────────────────────────────────────────────────────────
    # Builder-specific markers
    # ──────────────────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────────────────
    # Scenario / label normalisation helpers
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _label_has_phrase(normalized_label: str, phrase: str) -> bool:
        normalized_phrase = " ".join(str(phrase or "").lower().split())
        if not normalized_label or not normalized_phrase:
            return False
        return bool(re.search(
            rf"(?<![a-z0-9]){re.escape(normalized_phrase)}(?![a-z0-9])",
            normalized_label,
        ))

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

    @staticmethod
    def _normalize_visible_option_label(label: str) -> str:
        """Normalize option labels so fuzzy matching works for custom comboboxes."""
        normalized = re.sub(r"[^a-z0-9]+", " ", str(label or "").lower()).strip()
        return " ".join(normalized.split())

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

    @classmethod
    def _scenario_expected_text_for_label(cls, label: str, expectations: Dict[str, str]) -> str:
        """Map visible field labels to exact scenario text values."""
        normalized = " ".join(str(label or "").lower().split())
        for expectation_key, phrases in cls.SCENARIO_TEXT_EXPECTATION_LABELS:
            if any(cls._label_has_phrase(normalized, phrase) for phrase in phrases):
                return expectations.get(expectation_key, "")
        return ""

    @classmethod
    def _scenario_expected_option_for_label(cls, label: str, expectations: Dict[str, str]) -> str:
        """Map visible combobox labels to exact scenario option values."""
        normalized = " ".join(str(label or "").lower().split())
        for expectation_key, phrases in cls.SCENARIO_OPTION_EXPECTATION_LABELS:
            if any(cls._label_has_phrase(normalized, phrase) for phrase in phrases):
                return expectations.get(expectation_key, "")
        return ""

    # ──────────────────────────────────────────────────────────────────
    # Auth-surface helpers
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_auth_flow_state(text: str) -> Dict[str, object]:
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

    # ──────────────────────────────────────────────────────────────────
    # Structured UI state builder
    # ──────────────────────────────────────────────────────────────────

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
        rows = cls._extract_data_grid_rows(text)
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
        if rows:
            lines.append(f"- Visible data rows: {'; '.join(rows[:5])}")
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
