"""
Wall Street Survivor Site Strategy
Strategy for Wall Street Survivor stock trading flows.
"""

from typing import Dict, Any, Optional
from .base import SiteStrategy


class WallStreetStrategy(SiteStrategy):
    """Strategy for Wall Street Survivor stock trading simulation."""

    URL_PATTERNS = ["wallstreetsurvivor"]
    DEFAULT_MAX_STEPS = 45

    # Default credentials (should be overridden by persona/scenario)
    DEFAULT_USERNAME = ""
    DEFAULT_PASSWORD = ""

    def build_strategy(self, start_url: str) -> str:
        """Build Wall Street Survivor-specific navigation strategy."""
        credentials = self.get_credentials()
        username = credentials.get("username", "")
        password = credentials.get("password", "")

        vitesse = self.user.get("vitesse_navigation", "normale")
        patience_sec = self.user.get("patience_attente_sec", 15)
        device = self.user.get("device", "desktop")
        persona_id = self.user.get("id", "unknown")

        # Check if already logged in based on URL
        is_logged_in = (
            "/account/" in start_url.lower() or
            "/portfolio" in start_url.lower() or
            "dashboard" in start_url.lower()
        )

        if not username or not password:
            return self._build_no_credentials_strategy()
        elif is_logged_in:
            return self._build_logged_in_strategy(
                persona_id, username, device, vitesse, patience_sec
            )
        else:
            return self._build_login_strategy(
                persona_id, username, password, device, vitesse, patience_sec
            )

    def _build_no_credentials_strategy(self) -> str:
        """Strategy when no credentials are provided."""
        return (
            "WALL STREET SURVIVOR - NO CREDENTIALS:\n"
            "⚠️ No credentials provided for Wall Street Survivor.\n"
            "You will need to either:\n"
            "1. Navigate as a guest if possible\n"
            "2. Register a new account if required\n"
            "3. Use any demo/test mode available\n\n"
            "Try to explore the site and find stock information without logging in.\n"
        )

    def _build_logged_in_strategy(self, persona_id, username, device, vitesse, patience) -> str:
        """Strategy for already logged-in user."""
        speed_desc = "IMPULSIF" if vitesse == "rapide" else "NORMAL"
        return (
            f"WALL STREET SURVIVOR - ALREADY LOGGED IN ({persona_id} - {speed_desc}):\n\n"
            f"Session active as: {username}\n\n"
            "CRITICAL INSTRUCTIONS - MUST FOLLOW EXACTLY:\n\n"
            "### MODAL DISMISSAL (FIRST PRIORITY):\n"
            "Wall Street Survivor shows modals that MUST be dismissed first:\n"
            "1. FIRST: browser_press_key {{\"key\": \"Escape\"}} - try 2 times\n"
            "2. If Escape fails: browser_evaluate to click close button\n"
            "3. If still blocked: browser_navigate to bypass (continue anyway)\n"
            "4. DO NOT waste steps clicking random refs - use Escape or evaluate!\n\n"
            "### MAIN TASK (after modal dismissed):\n"
            "Step 1: browser_snapshot — verify Dashboard page is clear\n"
            "Step 2: Navigate to Quotes page: /quotes/quotesv2\n"
            "Step 3: Use browser_evaluate to search for NVDA (see SEARCH RULES)\n"
            "Step 4: Click NVDA result, then click Buy button\n"
            "Step 5: Submit Market Order for 10 shares\n\n"
            "RULES:\n"
            "- You are already logged in - DO NOT try to login again\n"
            "- If modal persists after 2 Escape attempts, NAVIGATE AROUND IT\n"
            "- Never waste >3 steps on modal dismissal - move on!\n"
            f"- {'Act FAST, skip verification' if vitesse == 'rapide' else 'Proceed carefully'}\n"
        )

    def _build_login_strategy(self, persona_id, username, password, device, vitesse, patience) -> str:
        """Strategy for login flow."""
        return (
            f"WALL STREET SURVIVOR LOGIN - AUTO-FILL ({persona_id}):\n\n"
            f"USERNAME: {username}\n"
            f"PASSWORD: {password}\n\n"
            "CRITICAL INSTRUCTIONS - MUST FOLLOW EXACTLY:\n\n"
            "Step 1: browser_navigate to https://www.wallstreetsurvivor.com/\n"
            "Step 2: browser_snapshot — capture the homepage\n"
            "Step 3: browser_click on the Login link\n"
            "Step 4: browser_snapshot — capture the login form\n"
            f"Step 5: browser_type username field with '{username}'\n"
            f"Step 6: browser_type password field with '{password}'\n"
            "Step 7: browser_click the 'Log me in' button\n"
            "Step 8: browser_snapshot — verify successful login\n"
            "Step 9: DONE — report that you successfully logged in\n\n"
            "RULES:\n"
            f"- Use EXACTLY these credentials: {username} / {password}\n"
            "- DO NOT generate or modify credentials\n"
            "- DO NOT try to register or create a new account\n"
            "- ONLY login with the provided credentials\n"
            "- If login fails, retry the same credentials (do not change them)\n"
        )

    def get_site_rules(self) -> str:
        """Get Wall Street Survivor-specific rules."""
        return (
            "WALL STREET SURVIVOR RULES (CRITICAL):\n\n"
            "1. SEARCH FIELD RULES:\n"
            "   - The stock search field uses React autocomplete\n"
            "   - browser_type with fill() does NOT trigger the dropdown\n"
            "   - MUST use browser_evaluate to type character by character\n\n"
            "   CORRECT way to search for NVDA:\n"
            "   ACTION: browser_evaluate\n"
            "   ACTION_INPUT: {\"function\": \"() => {\n"
            "     const inputs = document.querySelectorAll('input');\n"
            "     for (const input of inputs) {\n"
            "       const ph = input.placeholder || '';\n"
            "       if (ph.includes('AAPL') || ph.includes('symbol') || ph.includes('Search')) {\n"
            "         input.focus(); input.value = '';\n"
            "         ['N','V','D','A'].forEach(char => {\n"
            "           input.dispatchEvent(new KeyboardEvent('keydown', {key: char, bubbles: true}));\n"
            "           input.value += char;\n"
            "           input.dispatchEvent(new KeyboardEvent('keyup', {key: char, bubbles: true}));\n"
            "           input.dispatchEvent(new Event('input', {bubbles: true}));\n"
            "         });\n"
            "         return 'typed NVDA into: ' + ph;\n"
            "       }\n"
            "     }\n"
            "     return 'search field not found';\n"
            "   }\"}\n\n"
            "   After typing, wait 1500ms then snapshot to see dropdown.\n\n"
            "2. BUY FLOW:\n"
            "   - Look for 'Trade', 'Buy', or 'Buy/Sell' button on quotes page\n"
            "   - URL pattern for NVDA: /quotes/quotes?type=fullnewssummary&symbol=NVDA\n"
            "   - Select Market Order (default) - do NOT use Limit Order\n"
            "   - Enter quantity (default 10 shares) and submit\n"
            "   - DO NOT click 'Stock Market Simulator' — goes to homepage\n"
            "   - Stay on app.wallstreetsurvivor.com\n\n"
            "3. POPUP/MODAL HANDLING:\n"
            "   - 'Class Access Barrier' modal: Click 'Create Class', enter random name, submit\n"
            "   - Tour/Welcome modals: Click X or 'Skip' to dismiss\n"
            "   - Cookie/privacy banners: Click 'Accept' or X\n"
            "   - After ANY browser_click or browser_navigate, check for new modals\n"
            "   - Priority: Close popups BEFORE continuing with main task\n\n"
            "4. SNAPSHOT LIMITATION:\n"
            "   - MCP snapshot often shows Google Ads iframe content\n"
            "   - If you see 'iframe', 'googleadservices' in snapshot:\n"
            "     → DO NOT trust snapshot refs - they are from ad iframe!\n"
            "     → Use browser_evaluate to interact with main page directly\n"
            "     → Search field selector: .qmod-symbollookup\n\n"
            "5. ACTION_INPUT must be valid JSON.\n"
        )

    def get_selectors(self) -> Dict[str, str]:
        """Get Wall Street Survivor-specific selectors."""
        return {
            "search_field": ".qmod-symbollookup, input[placeholder*='Search'], input[placeholder*='symbol']",
            "login_link": "a[href*='/login'], a:contains('Login')",
            "buy_button": "button:contains('Buy'), a:contains('Buy'), .buy-button",
            "trade_button": "button:contains('Trade'), a:contains('Trade')",
            "portfolio_link": "a[href*='/portfolio']",
            "quotes_link": "a[href*='/quotes']",
        }

    def get_urls(self) -> Dict[str, str]:
        """Get Wall Street Survivor-specific URLs."""
        return {
            "homepage": "https://www.wallstreetsurvivor.com",
            "login": "https://www.wallstreetsurvivor.com/login",
            "quotes": "https://app.wallstreetsurvivor.com/quotes/quotesv2",
            "portfolio": "https://app.wallstreetsurvivor.com/account/portfolio",
            "dashboard": "https://app.wallstreetsurvivor.com/account/dashboard",
        }
