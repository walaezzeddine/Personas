"""Prompt builder for the MCP/ReAct browser execution loop."""

from typing import Any, Dict


def build_execution_policy_prompt(execution_policy: Dict[str, Any]) -> str:
    """Describe how this persona should differ during execution."""
    if not execution_policy:
        return ""

    pace = execution_policy.get("pace", "balanced")
    verification_depth = execution_policy.get("verification_depth", "normal")
    post_save_behavior = execution_policy.get("post_save_behavior", "list_then_details_if_needed")
    review_before_submit = bool(execution_policy.get("review_before_submit"))
    max_extra_steps = execution_policy.get("max_extra_verification_steps", 2)
    summary = execution_policy.get("behavior_summary", "")
    scenario_actions_required = bool(execution_policy.get("scenario_actions_required"))

    lines = [
        "## PERSONA EXECUTION POLICY",
        f"- Pace: {pace}.",
        f"- Verification depth: {verification_depth}.",
        f"- Post-save behavior: {post_save_behavior}.",
    ]
    if summary:
        lines.append(f"- Behavioral intent: {summary}")
    if scenario_actions_required:
        lines.append(
            "- The reviewed scenario actions are required checkpoints: follow them in order and preserve persona-specific review, fast-path, recovery, and verification behaviors."
        )
    if review_before_submit:
        lines.append("- Before saving/submitting, briefly review important visible values instead of rushing to submit.")

    if verification_depth == "deep" or post_save_behavior == "open_details_and_verify":
        lines.extend([
            "- After saving, do not stop at the first success toast or list row.",
            "- Search/filter for the created record if needed, open its View/details page or a read-only Edit fallback, then verify important saved fields before DONE.",
            "- A list row can help you find the record, but it is not enough to finish deep verification.",
            f"- Spend up to {max_extra_steps} extra verification actions after save when the UI offers a safe way to inspect the saved record.",
        ])
    elif verification_depth == "minimal" or post_save_behavior == "list_check_only":
        lines.extend([
            "- After saving, prefer the shortest valid verification path.",
            "- A success message or list row is enough when it visibly proves the required success criteria.",
            "- Open details only if the list/success state does not show enough evidence.",
            "- Do not click Edit or inspect saved fields one-by-one for a fast/minimal scenario unless the scenario explicitly asks for field-level saved values.",
        ])
    else:
        lines.extend([
            "- After saving, verify from the list when required values are visible.",
            "- Open details only when the list does not show enough evidence.",
        ])

    return "\n".join(lines) + "\n\n"


def build_post_submit_prompt_guidance(
    runtime_profile: Dict[str, Any],
    execution_policy: Dict[str, Any] | None = None,
) -> str:
    """Generic prompt guidance for verifying saved records after submit."""
    execution_policy = execution_policy or {}
    verification_depth = execution_policy.get("verification_depth", "normal")
    post_save_behavior = execution_policy.get("post_save_behavior", "")

    if verification_depth == "deep" or post_save_behavior == "open_details_and_verify":
        persona_line = (
            "- This persona requires deep verification: after saving, perform a deliberate verification pass. "
            "Open a View/details page to inspect saved values before DONE. Use Edit only as a read-only "
            "inspection fallback when no View/details action exists, and do not modify fields there.\n"
        )
    elif verification_depth == "minimal" or runtime_profile.get("impulsive"):
        persona_line = (
            "- This persona is faster/less patient: use the shortest available verification path, "
            "but still satisfy the scenario success criteria before DONE.\n"
        )
    else:
        persona_line = (
            "- This persona is balanced: verify from the list when the required values are visible; "
            "open details if the list does not show enough evidence.\n"
        )

    return (
        "## POST-SUBMIT VERIFICATION RULES\n"
        "- After any Save/Submit/Publish action, wait for processing and inspect the resulting page state.\n"
        "- Treat SUCCESS CRITERIA as a checklist. Do not answer DONE until each requested saved value is visible in a post-submit observation.\n"
        "- If you entered or selected required form values, verify the saved record shows the same values when the scenario asks for review/check/verify/association evidence.\n"
        "- If the saved row is not immediately visible, use search/filter with the exact name you entered, then take a browser_snapshot.\n"
        "- Do not start a second create flow just to prove the first one succeeded.\n"
        f"{persona_line}\n"
    )


def build_execution_prompt(
    *,
    scenario_desc_text: str,
    objectif: str,
    persona_id: str,
    device: str,
    start_url: str,
    runtime_profile: Dict[str, Any],
    key_actions_text: str,
    success_criteria_text: str,
    credentials_guidance: str,
    tools_text: str,
    site_rules: str,
    strategy: str,
    execution_policy: Dict[str, Any] | None = None,
) -> str:
    """Build the system prompt used by the browser ReAct loop."""
    execution_policy = execution_policy or {}
    policy_guidance = build_execution_policy_prompt(execution_policy)
    post_submit_guidance = build_post_submit_prompt_guidance(runtime_profile, execution_policy)
    behavior_summary = runtime_profile.get(
        "behavior_summary",
        "Follow the visible workflow at a balanced pace and wait briefly when the page appears to be progressing.",
    )
    preferred_wait = runtime_profile.get("preferred_wait_seconds", 4)

    return (
        "You are a web automation agent.\n\n"
        f"{scenario_desc_text}"
        f"OBJECTIVE: {objectif}\n"
        f"PERSONA: {persona_id} | device={device}\n"
        f"START URL: {start_url}\n\n"
        f"PERSONA EXECUTION STYLE: {behavior_summary}\n"
        f"WAITING PREFERENCE: this persona is comfortable waiting about {preferred_wait} seconds for a visible state change before changing strategy.\n\n"
        f"{key_actions_text}"
        f"{success_criteria_text}"
        f"{policy_guidance}"
        f"{post_submit_guidance}"
        f"{credentials_guidance}"
        f"TOOLS:\n{tools_text}\n\n"
        "RULES:\n"
        "0. If REQUIRED SCENARIO ACTIONS are provided, treat them as the ordered behavioral plan. Complete each checkpoint when the UI allows it, adapting only the concrete selector/ref/visible option to the current observation.\n"
        "0b. Do not collapse a deliberate persona's review/check/verify steps into a fast path, and do not add optional deep review for a fast persona unless success criteria require it.\n"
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
        "7b. Never output ACTION: None. If you are uncertain what changed, use browser_snapshot.\n"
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
    )
