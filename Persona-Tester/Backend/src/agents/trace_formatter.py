"""
trace_formatter.py
==================
Helpers that produce human-readable text for the execution log, step
summaries, and the prompts/messages that are sent to the LLM.
"""
from __future__ import annotations

from typing import Any, Dict, List


class TraceFormatter:
    """Pure-text formatting helpers; no I/O or browser interaction."""

    # ──────────────────────────────────────────────────────────────────
    # Message / content converters
    # ──────────────────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────────────────
    # Verification status text
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _strict_done_status_text(verification_state: Dict[str, Any]) -> str:
        """Build a one-line STRICT_DONE_STATUS banner for the observation feed."""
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

    # ──────────────────────────────────────────────────────────────────
    # Prompt / message builders
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_user_message(page_content: str, page_url: str, step: int) -> str:
        """Build the per-step user message for the non-MCP ReAct decide() loop."""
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
    def _build_credentials_guidance(credentials: Dict[str, str]) -> str:
        """Build generic credential instructions for the MCP prompt."""
        username = str(credentials.get("username") or "").strip()
        password = str(credentials.get("password") or "").strip()
        if not username or not password:
            return ""

        return (
            "## LOGIN CREDENTIALS\n"
            "Credentials are available to the runtime, but their values are not exposed in this prompt.\n"
            "Rules:\n"
            "- Never invent credentials.\n"
            "- Never register a new account.\n"
            "- If you see a login or sign-in page, inspect it first with browser_snapshot before typing.\n"
            "- Type __PERSONA_USERNAME__ in visible username/email fields.\n"
            "- Type __PERSONA_PASSWORD__ in visible password fields.\n\n"
        )

    @staticmethod
    def _build_mcp_task(user: Dict[str, Any], scenario: Any, start_url: str) -> str:
        """Compose the task description sent to the MCP-backed agent."""
        sc = scenario or {}
        scenario_block = ""
        if sc:
            scenario_block = (
                f"\nScenario : {sc.get('name', '')}\n"
                f"Goal     : {sc.get('objectif', sc.get('description', ''))}\n"
                f"Success  : {sc.get('critere_succes', '')}\n"
            )

        return (
            f"You are acting as: {user.get('id', 'persona')}\n"
            f"Objective: {user.get('objectif', '')}\n"
            f"{scenario_block}\n"
            f"Starting URL: {start_url}\n\n"
            "Use the available browser tools to complete the task. Navigate to the URL, "
            "interact with the page elements, and fulfil the scenario goal. "
            "When done, summarise what you did and the final outcome."
        )
