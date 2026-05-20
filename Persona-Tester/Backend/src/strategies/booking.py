"""
Booking.com Site Strategy
Strategy for Booking.com navigation flows.
"""

from typing import Dict, Any, Optional
from .base import SiteStrategy


class BookingStrategy(SiteStrategy):
    """Strategy for Booking.com hotel search and booking flows."""

    URL_PATTERNS = ["booking.com"]
    DEFAULT_MAX_STEPS = 50

    def build_strategy(self, start_url: str) -> str:
        """Build Booking.com-specific navigation strategy."""
        persona_nom = self.user.get("nom", "Voyageur")
        persona_objectif = self.user.get("objectif", "Réserver un hébergement")
        persona_actions = self.user.get("actions_site", [])
        persona_comportements = self.user.get("comportements_specifiques", [])
        persona_description = self.user.get("description", "")
        persona_motivation = self.user.get("motivation_principale", "")
        persona_douleurs = self.user.get("douleurs", [])

        vitesse = self.user.get("vitesse_navigation", "normale")
        sensibilite = self.user.get("sensibilite_prix", "normale")
        tolerance = self.user.get("tolerance_erreurs", "normale")
        patience_sec = self.user.get("patience_attente_sec", 15)
        device = self.user.get("device", "desktop")
        persona_id = self.user.get("id", "unknown")

        # Format persona-specific content
        actions_text = "\n".join([f"   • {a}" for a in persona_actions]) if persona_actions else "   • Navigation normale"
        comportements_text = "\n".join([f"   • {c}" for c in persona_comportements]) if persona_comportements else ""
        douleurs_text = ", ".join(persona_douleurs) if persona_douleurs else "Aucune"

        # Determine scenario context
        booking_target_city = (
            self.scenario.get("destination")
            or self.scenario.get("target_city")
            or self.scenario.get("city")
            or self.scenario.get("location")
            or self.scenario.get("objectif")
            or persona_objectif
        )

        if vitesse == "rapide":
            return self._build_rapide_strategy(
                persona_id, persona_nom, persona_objectif, persona_description,
                persona_motivation, douleurs_text, actions_text, comportements_text,
                device, patience_sec, sensibilite, tolerance, booking_target_city
            )
        else:
            return self._build_prudent_strategy(
                persona_id, persona_nom, persona_objectif, persona_description,
                persona_motivation, douleurs_text, actions_text, comportements_text,
                device, patience_sec, sensibilite, tolerance, booking_target_city
            )

    def _build_rapide_strategy(self, persona_id, persona_nom, objectif, description,
                                motivation, douleurs, actions, comportements,
                                device, patience, sensibilite, tolerance, target_city) -> str:
        """Fast/impulsive booking strategy."""
        return (
            f"PERSONA PROFILE ({persona_id} - {persona_nom}):\n"
            f"  Objectif: {objectif}\n"
            f"  Device: {device} | Vitesse: rapide | Patience: {patience}s\n"
            f"  Sensibilité prix: {sensibilite} | Tolérance erreurs: {tolerance}\n"
            f"  Description: {description}\n"
            f"  Motivation: {motivation}\n"
            f"  Douleurs à éviter: {douleurs}\n\n"
            f"COMPORTEMENTS ATTENDUS:\n{actions}\n"
            f"{comportements}\n\n"
            "STRATEGY — Follow the scenario, not a fixed city path:\n"
            "Step 1: browser_navigate to https://www.booking.com\n"
            "Step 2: browser_snapshot to inspect the homepage and close any popup\n"
            f"Step 3: type the scenario destination '{target_city}' into the visible destination field, wait for autocomplete, then click the matching suggestion\n"
            "Step 4: use the scenario's date instruction or the visible weekend shortcut if the scenario says weekend trip\n"
            "Step 5: tap the blue search button only after destination and dates are set\n"
            "Step 6: wait for results, then refresh only if the scenario or spinner indicates it is needed\n"
            "Step 7: browser_snapshot to inspect the results list\n"
            "Step 8: use the visible sort control and choose the lowest-price option when the scenario is budget-focused\n"
            "Step 9: choose the first visible hotel that matches the scenario constraints and budget\n"
            "Step 10: open the room/details screen that the scenario requires\n"
            "Step 11: DONE — report the confirmation state or the final visible outcome required by the scenario\n\n"
            "RULES:\n"
            "- Act quickly, but never leave the scenario path.\n"
            "- Do not substitute a different city, promo card, or shortcut unless the scenario explicitly requests it.\n"
            "- Keep using visible controls from the latest snapshot.\n"
            f"- If page takes more than {patience}s, abandon and move on.\n"
        )

    def _build_prudent_strategy(self, persona_id, persona_nom, objectif, description,
                                 motivation, douleurs, actions, comportements,
                                 device, patience, sensibilite, tolerance, target_city) -> str:
        """Slow/careful booking strategy."""
        return (
            f"PERSONA PROFILE ({persona_id} - {persona_nom}):\n"
            f"  Objectif: {objectif}\n"
            f"  Device: {device} | Vitesse: lente | Patience: {patience}s\n"
            f"  Sensibilité prix: {sensibilite} | Tolérance erreurs: {tolerance}\n"
            f"  Description: {description}\n"
            f"  Motivation: {motivation}\n"
            f"  Douleurs à éviter: {douleurs}\n\n"
            f"COMPORTEMENTS ATTENDUS:\n{actions}\n"
            f"{comportements}\n\n"
            "STRATEGY — Navigation prudente sur Booking.com:\n"
            "Step 1: browser_navigate to https://www.booking.com\n"
            "Step 2: browser_snapshot — dismiss any popup and observe the homepage\n"
            f"Step 3: click the visible destination field, then type the scenario destination '{target_city}'\n"
            "Step 4: wait for autocomplete, snapshot the suggestions, and click the visible match\n"
            "Step 5: choose dates according to the scenario instructions or the visible weekend shortcut\n"
            "Step 6: snapshot to confirm destination and dates before searching\n"
            "Step 7: click Search only after the fields are set\n"
            "Step 8: wait for results, then snapshot the results list\n"
            "Step 9: use the visible sort control to choose the lowest-price option when the scenario is budget-focused\n"
            "Step 10: compare visible options if the scenario asks for it, then open the best matching hotel\n"
            "Step 11: snapshot the hotel details or confirmation screen required by the scenario\n"
            "Step 12: DONE — report the visible outcome required by the scenario\n\n"
            "RULES:\n"
            "- Compare visible options before deciding when the scenario calls for it.\n"
            "- Verify destination, dates, and sort state before continuing.\n"
            f"- Take your time, you have {patience}s patience.\n"
            "- Stay on the scenario path and do not switch to a different city or promo card.\n"
            "- Do NOT use browser_evaluate to set destination/date/sort values.\n"
            "- Always keep autocomplete dropdown visible and click the visible suggestion.\n"
            "- NEVER click header/help/login links while filling search form.\n"
            "- Never click Search button before destination dropdown has been selected.\n"
        )

    def get_site_rules(self) -> str:
        """Get Booking.com-specific rules."""
        return (
            "BOOKING.COM RULES (CRITICAL):\n"
            "1. Use ONLY visible interactions: browser_click, browser_type, browser_press_key, browser_snapshot.\n"
            "2. For destination: click 'Où allez-vous ?' combobox, type, wait, snapshot, click suggestion.\n"
            "3. For date picker: click visible date field/button refs, then visible calendar day refs.\n"
            "4. NEVER use browser_evaluate to select dates, open date picker, fill destination.\n"
            "5. browser_evaluate is allowed ONLY for scrolling: {\"function\": \"() => window.scrollBy(0, 3000)\"}.\n"
            "6. If a popup/modal blocks, dismiss it (close button or Escape), then continue.\n"
            "7. If a click opens Help/Login pages, return to search/results page.\n"
            "8. NEVER attempt actual booking or payment.\n"
        )

    def get_selectors(self) -> Dict[str, str]:
        """Get Booking.com-specific selectors."""
        return {
            "search_input": "input[placeholder*='destination'], input[placeholder*='where are you going'], [role='combobox']",
            "date_picker": "[data-testid='date-input-field']",
            "search_button": "button[type='submit'], [data-testid='searchbox-submit']",
            "sort_dropdown": "[data-testid='sort-selector']",
            "sort_lowest_price": "button:contains('Price'), button:contains('Lowest price'), button:contains('Prix')",
        }

    def get_urls(self) -> Dict[str, str]:
        """Get Booking.com-specific URLs."""
        return {
            "homepage": "https://www.booking.com",
            "help": "https://secure.booking.com/help.html",
            "account": "https://account.booking.com/sign-in",
        }
