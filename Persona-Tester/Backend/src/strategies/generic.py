"""
Generic Site Strategy
Default strategy for unknown or unsupported sites.
"""

from typing import Dict, Any, Optional
from .base import SiteStrategy


class GenericStrategy(SiteStrategy):
    """Generic strategy for sites without specific implementations."""

    URL_PATTERNS = []  # Empty = catches everything not matched
    DEFAULT_MAX_STEPS = 30

    def __init__(self, user: Dict[str, Any], scenario: Optional[Dict[str, Any]] = None):
        super().__init__(user, scenario)

    def build_strategy(self, start_url: str) -> str:
        """Build generic navigation strategy."""
        vitesse = self.user.get("vitesse_navigation", "normale")
        sensibilite = self.user.get("sensibilite_prix", "normale")
        tolerance = self.user.get("tolerance_erreurs", "normale")
        patience_sec = self.user.get("patience_attente_sec", 15)
        device = self.user.get("device", "desktop")

        # Determine buyer type based on traits
        if vitesse == "rapide" and sensibilite == "faible":
            return self._build_impatient_strategy(device, vitesse, sensibilite, tolerance, patience_sec)
        elif vitesse == "lente" or sensibilite == "haute":
            return self._build_prudent_strategy(device, vitesse, sensibilite, tolerance, patience_sec)
        else:
            return self._build_normal_strategy(device, vitesse, sensibilite, tolerance, patience_sec)

    def _build_impatient_strategy(self, device, vitesse, sensibilite, tolerance, patience_sec) -> str:
        """Strategy for fast-moving users on unknown sites."""
        return (
            "PERSONA PROFILE (fast_generic_user):\n"
            f"  device={device}, vitesse_navigation={vitesse}, "
            f"sensibilite_prix={sensibilite}, "
            f"tolerance_erreurs={tolerance}, "
            f"patience_attente_sec={patience_sec}\n\n"
            "STRATEGY:\n"
            "- You are goal-focused and move quickly.\n"
            "- Use the current OBSERVATION to find the shortest visible path toward the objective.\n"
            "- Prefer obvious primary actions, search, filters, or direct entry points over exploration.\n"
            "- If a page looks like authentication, inspect it first, then complete login with the provided credentials.\n"
            "- If an action fails, try one nearby alternative and keep momentum.\n"
            f"- If a page takes more than {patience_sec}s, avoid waiting longer than necessary.\n"
            "- Once the objective is visibly achieved, stop promptly.\n"
        )

    def _build_prudent_strategy(self, device, vitesse, sensibilite, tolerance, patience_sec) -> str:
        """Strategy for careful users on unknown sites."""
        return (
            "PERSONA PROFILE (careful_generic_user):\n"
            f"  device={device}, vitesse_navigation={vitesse}, "
            f"sensibilite_prix={sensibilite}, "
            f"tolerance_erreurs={tolerance}, "
            f"patience_attente_sec={patience_sec}\n\n"
            "STRATEGY:\n"
            "- You are careful and verification-oriented.\n"
            "- Before typing or clicking into important flows, inspect the current page with browser_snapshot.\n"
            "- If the task depends on picking the right record, project, form, or option, verify the surrounding context first.\n"
            "- Use search, filters, page labels, and visible status cues to reduce mistakes before committing.\n"
            "- If the page is long, scroll in small steps and snapshot after scrolling so you can compare what changed.\n"
            "- If a login screen appears, do not guess selectors or credentials; inspect first, then log in with the provided credentials.\n"
            f"- You are patient: you can wait up to {patience_sec}s when a page is genuinely loading.\n"
            "- Prefer correctness over speed, but keep moving once the right path is clear.\n"
        )

    def _build_normal_strategy(self, device, vitesse, sensibilite, tolerance, patience_sec) -> str:
        """Strategy for balanced users on unknown sites."""
        return (
            "PERSONA PROFILE (balanced_generic_user):\n"
            f"  device={device}, vitesse_navigation={vitesse}, "
            f"sensibilite_prix={sensibilite}, "
            f"tolerance_erreurs={tolerance}, "
            f"patience_attente_sec={patience_sec}\n\n"
            "STRATEGY:\n"
            "- You balance speed with verification.\n"
            "- Use the visible page structure to choose a sensible next step toward the objective.\n"
            "- Inspect forms, tables, search, filters, and navigation labels before committing to a path.\n"
            "- If a login page appears, snapshot it first, then use the provided credentials.\n"
            "- If errors occur, retry once with a better-informed action, then choose an alternative path.\n"
            "- Complete the task efficiently without rushing or over-analyzing.\n"
        )

    def get_site_rules(self) -> str:
        """Get generic site rules."""
        return (
            "GENERIC SITE RULES:\n"
            "1. The ONLY valid use of browser_evaluate is scrolling: "
            "browser_evaluate {\"function\": \"() => window.scrollBy(0, 3000)\"}.\n"
            "2. CRITICAL: browser_evaluate ONLY accepts {\"function\": \"...\"} parameter.\n"
            "3. NEVER use browser_evaluate to query the DOM, type, or inspect elements.\n"
            "4. To scroll: browser_evaluate {\"function\": \"() => window.scrollBy(0, 3000)\"}, "
            "then immediately browser_snapshot.\n"
            "5. ACTION_INPUT must be valid JSON: {\"key\": \"value\"}.\n"
            "6. If a login or sign-in page appears, use browser_snapshot before browser_type or browser_click.\n"
            "7. Use provided credentials exactly as given; never invent them.\n"
            "8. If a modal/popup blocks clicks, close it first (Escape or close button).\n"
            "9. If you are repeatedly sent back to the same page, inspect the current page instead of navigating again.\n"
        )

    def get_selectors(self) -> Dict[str, str]:
        """No specific selectors for generic sites."""
        return {}

    def get_urls(self) -> Dict[str, str]:
        """No specific URLs for generic sites."""
        return {}
