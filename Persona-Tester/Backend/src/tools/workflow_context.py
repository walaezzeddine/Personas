"""Workflow-context retrieval helpers.

These helpers keep the crawl broad but narrow the LLM prompt to the pages,
controls, and verification cues that matter for the current objective/Gherkin.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List


_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over",
    "your", "their", "then", "when", "using", "visible", "relevant",
    "site", "website", "page", "workflow", "state", "area", "path",
    "name", "title", "button", "link", "field", "option", "record",
    "create", "click", "fill", "complete", "open", "use",
    "une", "des", "les", "pour", "avec", "dans", "sur", "ces",
    "a", "an", "to", "of", "in", "on",
}

_PRIORITY_KEYWORDS = {
    "project", "projects", "funding", "round", "rounds", "user", "users",
    "assign", "assigned", "assignment", "document", "documents",
    "upload", "applicant", "organisation", "actions", "search", "confirm",
    "save", "create", "form", "forms", "status",
}

_SUBJECT_TOKENS = {"project", "projects", "funding", "round", "rounds", "user", "users", "document", "documents", "form", "forms"}


def _normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


def _normalize_phrase(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _phrase_contains(normalized: str, phrase: str) -> bool:
    phrase = _normalize_phrase(phrase)
    if not normalized or not phrase:
        return False
    if " " in phrase:
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", normalized))
    return bool(re.search(rf"\b{re.escape(phrase)}\b", normalized))


def _phrase_contains_any(normalized: str, phrases: tuple[str, ...]) -> bool:
    return any(_phrase_contains(normalized, phrase) for phrase in phrases)


def _is_ambiguous_short_label(label: str) -> bool:
    compact = _normalize_text(label)
    if not compact:
        return True
    if len(compact) <= 2:
        return True
    if len(compact) <= 3 and compact.lower() in {"btn", "nav", "tag"}:
        return True
    return False


def _is_usable_label(label: str) -> bool:
    compact = _normalize_text(label)
    lowered = compact.lower()
    if not compact or _is_ambiguous_short_label(compact):
        return False
    if lowered.startswith("http://") or lowered.startswith("https://") or lowered.startswith("/"):
        return False
    if "://" in lowered:
        return False
    return True


def _phrase_keywords(*values: str) -> List[str]:
    tokens: List[str] = []
    for value in values:
        for token in re.findall(r"[a-z0-9&]+", str(value or "").lower()):
            if len(token) <= 2 or token in _STOPWORDS or token in tokens:
                continue
            tokens.append(token)
    return tokens


def _subject_priority(objective: str, gherkin_summary: Dict[str, Any] | None) -> List[str]:
    keywords = _gherkin_keywords(gherkin_summary, objective)
    ordered: List[str] = []
    for token in keywords:
        if token in _SUBJECT_TOKENS and token not in ordered:
            ordered.append(token)
    return ordered


def _primary_subject(objective: str, gherkin_summary: Dict[str, Any] | None) -> str:
    ordered = _subject_priority(objective, gherkin_summary)
    return ordered[0] if ordered else ""


def _label_subjects(label: str) -> List[str]:
    return [token for token in _phrase_keywords(label) if token in _SUBJECT_TOKENS]


def _is_navigation_label(label: str) -> bool:
    lowered = _normalize_phrase(label)
    return lowered in {
        "projects", "project", "users", "user", "funding rounds", "funding round",
        "documents", "document", "scheme manager", "forms", "form",
    }


def _is_create_action(label: str) -> bool:
    lowered = _normalize_phrase(label)
    return _phrase_contains_any(lowered, ("create", "new", "add"))


def _is_commit_action(label: str) -> bool:
    lowered = _normalize_phrase(label)
    return _phrase_contains_any(lowered, ("save", "publish", "submit", "confirm", "continue", "finish"))


def _is_reference_field(label: str) -> bool:
    lowered = _normalize_phrase(label)
    if _is_create_action(lowered) or _is_commit_action(lowered):
        return False
    return _phrase_contains_any(lowered, (
        "funding round", "organisation", "organization", "application type",
        "project type", "type", "name", "description", "category", "role", "email",
    ))


def _is_selection_action(label: str) -> bool:
    lowered = _normalize_phrase(label)
    return _phrase_contains_any(lowered, ("assign", "select", "choose", "search", "open", "manage", "edit", "view"))


def _objective_conflicts_with_label(label: str, objective: str, gherkin_summary: Dict[str, Any] | None) -> bool:
    desired_subjects = _subject_priority(objective, gherkin_summary)
    primary_subject = _primary_subject(objective, gherkin_summary)
    label_subjects = _label_subjects(label)
    if not desired_subjects or not label_subjects:
        return False
    if any(subject in desired_subjects for subject in label_subjects):
        if primary_subject and ( _is_commit_action(label) or _is_create_action(label) ):
            return primary_subject not in label_subjects
        return False
    save_like = _is_commit_action(label) or _is_create_action(label)
    return save_like


def _gherkin_keywords(gherkin_summary: Dict[str, Any] | None, objective: str = "") -> List[str]:
    summary = gherkin_summary if isinstance(gherkin_summary, dict) else {}
    phrases: List[str] = [objective]
    for key in ("feature", "scenario"):
        phrases.append(str(summary.get(key) or ""))
    for bucket in ("given", "when", "then"):
        phrases.extend(str(item or "") for item in (summary.get(bucket) or []))

    keywords = _phrase_keywords(*phrases)
    priority = [token for token in keywords if token in _PRIORITY_KEYWORDS]
    remainder = [token for token in keywords if token not in priority]
    return (priority + remainder)[:20]


def _score_page_relevance(page: Dict[str, Any], keywords: List[str]) -> int:
    if not isinstance(page, dict) or not keywords:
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
        if _phrase_contains(url.replace("/", " "), keyword):
            score += 5
        if _phrase_contains(title, keyword):
            score += 4
        if _phrase_contains(page_keywords, keyword):
            score += 4
        if _phrase_contains(task_fields, keyword):
            score += 3
        if (
            _phrase_contains(table_text, keyword)
            or _phrase_contains(dialog_text, keyword)
            or _phrase_contains(verification_text, keyword)
        ):
            score += 4
        elif _phrase_contains(combined, keyword):
            score += 1

    if role == "assignment" and any(token in keywords for token in ("assign", "assignment", "assigned")):
        score += 6
    if role == "verification" and any(token in keywords for token in ("assigned", "confirm", "project", "user", "document")):
        score += 4
    if role == "list" and any(token in keywords for token in ("project", "projects", "user", "users", "funding", "round", "document")):
        score += 3
    if role == "create" and any(token in keywords for token in ("create", "new", "save", "project", "form", "document")):
        score += 4
    if role == "auth":
        score += 1
    return score


def select_relevant_pages(
    website_analysis: Dict[str, Any],
    objective: str,
    gherkin_summary: Dict[str, Any] | None,
    max_pages: int = 5,
) -> List[Dict[str, Any]]:
    """Pick the highest-signal pages for the current objective/business story."""
    pages = website_analysis.get("pages_crawled") or []
    if not isinstance(pages, list):
        return []

    keywords = _gherkin_keywords(gherkin_summary, objective)
    scored: List[tuple[int, int, Dict[str, Any]]] = []
    for idx, page in enumerate(pages):
        score = _score_page_relevance(page, keywords)
        if score > 0:
            scored.append((score, idx, page))

    scored.sort(key=lambda item: (-item[0], item[1]))
    selected = [page for _, _, page in scored[:max_pages]]
    if selected:
        return selected
    return [page for page in pages[:max_pages] if isinstance(page, dict)]


def build_workflow_context(
    relevant_pages: List[Dict[str, Any]],
    objective: str = "",
    gherkin_summary: Dict[str, Any] | None = None,
    website_analysis: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build a compact structured workflow slice for persona/scenario generation."""
    analysis = website_analysis if isinstance(website_analysis, dict) else {}
    summary = gherkin_summary if isinstance(gherkin_summary, dict) else {}
    keywords = _gherkin_keywords(summary, objective)
    primary_subject = _primary_subject(objective, summary)
    ordered_subjects = _subject_priority(objective, summary)

    labels: List[str] = []
    navigation_labels: List[str] = []
    primary_actions: List[str] = []
    create_actions: List[str] = []
    commit_actions: List[str] = []
    selection_actions: List[str] = []
    dialog_actions: List[str] = []
    dialog_fields: List[str] = []
    required_fields: List[str] = []
    reference_fields: List[str] = []
    verification_targets: List[str] = []
    page_roles: List[str] = []
    page_titles: List[str] = []
    table_names: List[str] = []
    evidence_lines: List[str] = []

    def add_unique(bucket: List[str], value: Any) -> None:
        normalized = _normalize_text(value)
        if _is_usable_label(normalized) and normalized not in bucket:
            bucket.append(normalized)

    for page in relevant_pages:
        role = _normalize_text(page.get("page_role"))
        title = _normalize_text(page.get("title"))
        url = _normalize_text(page.get("url"))
        if role and role not in page_roles:
            page_roles.append(role)
        if title and title not in page_titles:
            page_titles.append(title)
        if title:
            add_unique(labels, title)
        if title or url:
            evidence_lines.append(" / ".join(part for part in [role, title, url] if part))

        for task_field in page.get("task_fields") or []:
            add_unique(labels, task_field)
            if _is_reference_field(str(task_field or "")):
                add_unique(reference_fields, task_field)

        for table in page.get("observed_tables") or []:
            add_unique(table_names, table.get("name", ""))
            add_unique(labels, table.get("name", ""))
            for column in table.get("columns") or []:
                add_unique(labels, column)
                if _is_reference_field(str(column or "")):
                    add_unique(reference_fields, column)
            for action in table.get("row_actions") or []:
                if _objective_conflicts_with_label(str(action or ""), objective, summary):
                    continue
                add_unique(labels, action)
                add_unique(primary_actions, action)
                if _is_create_action(str(action or "")):
                    add_unique(create_actions, action)
                if _is_commit_action(str(action or "")):
                    add_unique(commit_actions, action)
                if _is_selection_action(str(action or "")):
                    add_unique(selection_actions, action)

        for dialog in page.get("observed_dialogs") or []:
            add_unique(labels, dialog.get("title", ""))
            for action in dialog.get("actions") or []:
                if _objective_conflicts_with_label(str(action or ""), objective, summary):
                    continue
                add_unique(labels, action)
                add_unique(dialog_actions, action)
                add_unique(primary_actions, action)
                if _is_create_action(str(action or "")):
                    add_unique(create_actions, action)
                if _is_commit_action(str(action or "")):
                    add_unique(commit_actions, action)
                if _is_selection_action(str(action or "")):
                    add_unique(selection_actions, action)
            for field in dialog.get("fields") or []:
                add_unique(labels, field)
                add_unique(dialog_fields, field)
                add_unique(required_fields, field)
                if _is_reference_field(str(field or "")):
                    add_unique(reference_fields, field)

        for target in page.get("observed_verification_targets") or []:
            add_unique(labels, target)
            add_unique(verification_targets, target)

    top_controls = analysis.get("observed_controls") or []
    if isinstance(top_controls, list):
        for control in top_controls[:80]:
            if not isinstance(control, dict):
                continue
            label = _normalize_text(control.get("label"))
            kind = _normalize_text(control.get("kind")).lower()
            if not _is_usable_label(label):
                continue
            label_norm = _normalize_phrase(label)
            if keywords and not any(keyword in label_norm for keyword in keywords):
                continue
            add_unique(labels, label)
            if kind in {"link", "button"} and _is_navigation_label(label):
                add_unique(navigation_labels, label)
            if kind in {"button", "link", "option"}:
                if _objective_conflicts_with_label(label, objective, summary):
                    continue
                add_unique(primary_actions, label)
                if _is_create_action(label):
                    add_unique(create_actions, label)
                if _is_commit_action(label):
                    add_unique(commit_actions, label)
                if _is_selection_action(label):
                    add_unique(selection_actions, label)
            if kind == "field":
                add_unique(required_fields, label)
                if _is_reference_field(label):
                    add_unique(reference_fields, label)

    structured_required = analysis.get("required_field_labels") or []
    if isinstance(structured_required, list):
        for label in structured_required[:24]:
            add_unique(required_fields, label)
            add_unique(labels, label)
            if _is_reference_field(str(label or "")):
                add_unique(reference_fields, label)

    grounding_terms: List[str] = []
    for candidate in (
        navigation_labels
        + table_names
        + create_actions
        + commit_actions
        + selection_actions
        + primary_actions
        + dialog_fields
        + reference_fields
        + required_fields
        + verification_targets
        + page_titles
    ):
        normalized = _normalize_text(candidate)
        if normalized and normalized.lower() not in {term.lower() for term in grounding_terms}:
            grounding_terms.append(normalized)
        if len(grounding_terms) >= 16:
            break

    if ordered_subjects:
        prioritized_terms: List[str] = []
        remaining_terms: List[str] = []
        for term in grounding_terms:
            subjects = _label_subjects(term)
            if primary_subject and primary_subject in subjects:
                prioritized_terms.append(term)
            elif any(subject in ordered_subjects for subject in subjects):
                prioritized_terms.append(term)
            else:
                remaining_terms.append(term)
        grounding_terms = prioritized_terms + remaining_terms

    gherkin_actions = [_normalize_text(item) for item in (summary.get("when") or []) if _normalize_text(item)]
    gherkin_outcomes = [_normalize_text(item) for item in (summary.get("then") or []) if _normalize_text(item)]
    gherkin_preconditions = [_normalize_text(item) for item in (summary.get("given") or []) if _normalize_text(item)]

    lines: List[str] = []
    if summary.get("scenario"):
        lines.append(f"- Workflow target: {_normalize_text(summary.get('scenario'))}")
    elif objective:
        lines.append(f"- Workflow target: {_normalize_text(objective)}")
    if navigation_labels:
        lines.append("- Relevant navigation: " + ", ".join(navigation_labels[:6]))
    if create_actions:
        lines.append("- Create actions: " + ", ".join(create_actions[:6]))
    if selection_actions:
        lines.append("- Selection actions: " + ", ".join(selection_actions[:6]))
    if commit_actions:
        lines.append("- Commit actions: " + ", ".join(commit_actions[:6]))
    if primary_actions:
        lines.append("- Primary actions: " + ", ".join(primary_actions[:8]))
    if reference_fields:
        lines.append("- Reference fields: " + ", ".join(reference_fields[:8]))
    if required_fields:
        lines.append("- Required or visible fields: " + ", ".join(required_fields[:8]))
    if verification_targets:
        lines.append("- Verification targets: " + ", ".join(verification_targets[:6]))
    if gherkin_actions:
        lines.append("- Business actions: " + "; ".join(gherkin_actions[:5]))
    if gherkin_outcomes:
        lines.append("- Business outcomes: " + "; ".join(gherkin_outcomes[:4]))

    return {
        "objective": _normalize_text(objective),
        "primary_subject": primary_subject,
        "subject_priority": ordered_subjects,
        "feature": _normalize_text(summary.get("feature", "")),
        "scenario": _normalize_text(summary.get("scenario", "")),
        "gherkin_preconditions": gherkin_preconditions[:4],
        "gherkin_actions": gherkin_actions[:6],
        "gherkin_outcomes": gherkin_outcomes[:5],
        "keywords": keywords,
        "page_roles": page_roles[:8],
        "page_titles": page_titles[:8],
        "relevant_page_urls": [_normalize_text(page.get("url")) for page in relevant_pages[:6] if _normalize_text(page.get("url"))],
        "navigation_labels": navigation_labels[:8],
        "primary_actions": primary_actions[:12],
        "create_actions": create_actions[:8],
        "commit_actions": commit_actions[:8],
        "selection_actions": selection_actions[:8],
        "dialog_actions": dialog_actions[:12],
        "dialog_fields": dialog_fields[:12],
        "required_fields": required_fields[:12],
        "reference_fields": reference_fields[:12],
        "verification_targets": verification_targets[:12],
        "table_names": table_names[:8],
        "control_labels": labels[:36],
        "grounding_terms": grounding_terms,
        "evidence_lines": evidence_lines[:10],
        "llm_context": "\n".join(lines) if lines else "- No workflow-specific evidence was extracted.",
    }
