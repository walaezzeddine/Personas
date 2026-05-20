"""
Demoblaze Site Strategy
Strategy for Demoblaze e-commerce flows.
"""

from typing import Dict, Any, Optional
from .base import SiteStrategy


class DemoblazeStrategy(SiteStrategy):
    """Strategy for Demoblaze product browsing and cart flows."""

    URL_PATTERNS = ["demoblaze"]
    DEFAULT_MAX_STEPS = 25

    def build_strategy(self, start_url: str) -> str:
        """Build Demoblaze-specific navigation strategy."""
        vitesse = self.user.get("vitesse_navigation", "normale")
        sensibilite = self.user.get("sensibilite_prix", "normale")
        tolerance = self.user.get("tolerance_erreurs", "normale")
        patience_sec = self.user.get("patience_attente_sec", 15)
        device = self.user.get("device", "desktop")
        persona_id = self.user.get("id", "unknown")

        if vitesse == "rapide":
            return self._build_rapide_strategy(
                device, vitesse, sensibilite, tolerance, patience_sec
            )
        else:
            return self._build_prudent_strategy(
                device, vitesse, sensibilite, tolerance, patience_sec
            )

    def _build_rapide_strategy(self, device, vitesse, sensibilite, tolerance, patience_sec) -> str:
        """Fast/impulsive Demoblaze strategy."""
        return (
            "PERSONA PROFILE (acheteur_impatient on Demoblaze):\n"
            f"  device={device}, vitesse_navigation={vitesse}, "
            f"sensibilite_prix={sensibilite}, "
            f"tolerance_erreurs={tolerance}, "
            f"patience_attente_sec={patience_sec}\n\n"
            "STRATEGY:\n"
            "- You are in a hurry and browsing on mobile.\n"
            "- Navigate to the homepage and click the first visible category (typically Phones).\n"
            "- Pick the first visible product from that category.\n"
            "- Open product detail, click Add to cart, then DONE immediately.\n"
            "- Do NOT browse other categories.\n"
            f"- If a page takes more than {patience_sec}s, move on immediately.\n"
            "- When done, say DONE immediately — do NOT take extra steps.\n"
        )

    def _build_prudent_strategy(self, device, vitesse, sensibilite, tolerance, patience_sec) -> str:
        """Slow/careful Demoblaze strategy."""
        return (
            "PERSONA PROFILE (acheteur_prudent on Demoblaze):\n"
            f"  device={device}, vitesse_navigation={vitesse}, "
            f"sensibilite_prix={sensibilite}, "
            f"tolerance_erreurs={tolerance}, "
            f"patience_attente_sec={patience_sec}\n\n"
            "STRATEGY:\n"
            "- You are careful and thorough, browsing on desktop with no rush.\n"
            "- Visit ALL categories: Phones, Laptops, Monitors.\n"
            "- In each category, capture all visible products and prices (use pagination if Next is available).\n"
            "- Keep a running list across categories, then compare ALL prices globally.\n"
            "- Select the absolute cheapest product across all categories.\n"
            "- Open product details, click Add to cart, then DONE.\n"
            f"- You are patient: you can wait up to {patience_sec}s for page updates.\n"
        )

    def get_site_rules(self) -> str:
        """Get Demoblaze-specific rules."""
        return (
            "DEMOBLAZE RULES (CRITICAL):\n"
            "1. ALERT DIALOG HANDLING: After clicking Add to cart, an alert 'Product added' appears.\n"
            "2. You MUST call browser_handle_dialog immediately:\n"
            "   ACTION: browser_handle_dialog\n"
            "   ACTION_INPUT: {\"accept\": true}\n"
            "3. Do this BEFORE any other action — the alert blocks ALL tools if not dismissed.\n"
            "4. Only after browser_handle_dialog succeeds, navigate to cart.html to verify.\n"
            "5. All categories are on index.html only — click sidebar links:\n"
            "   - Phones: click 'Phones' in left sidebar\n"
            "   - Laptops: click 'Laptops' in left sidebar\n"
            "   - Monitors: click 'Monitors' in left sidebar\n"
            "6. NEVER navigate to /phones.html, /laptops.html, /monitors.html — they return 404.\n"
            "7. After clicking category link, take browser_snapshot to see products.\n"
            "8. If modal state contains alert dialog, ALWAYS call browser_handle_dialog next.\n"
            "9. ACTION_INPUT must be valid JSON.\n"
            "10. Compare all observed prices and pick cheapest in prudent mode.\n"
            "11. If modal/popup blocks clicks, close it first (Escape or close button).\n"
        )

    def get_selectors(self) -> Dict[str, str]:
        """Get Demoblaze-specific selectors."""
        return {
            "phones_category": "a[href='#'][onclick*=\"phones\"]",
            "laptops_category": "a[href='#'][onclick*=\"laptop\"]",
            "monitors_category": "a[href='#'][onclick*=\"monitors\"]",
            "add_to_cart": "a[href='#'][onclick*=\"cart\"]",
            "cart_link": "a[href='cart.html']",
            "product_name": ".name",
            "product_price": ".price",
        }

    def get_urls(self) -> Dict[str, str]:
        """Get Demoblaze-specific URLs."""
        return {
            "homepage": "https://www.demoblaze.com",
            "cart": "https://www.demoblaze.com/cart.html",
        }
