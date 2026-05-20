"""
ParaBank Site Strategy
Strategy for ParaBank banking flows (transfer, bill pay, transactions).
"""

from typing import Dict, Any, Optional
from .base import SiteStrategy


class ParabankStrategy(SiteStrategy):
    """Strategy for ParaBank banking operations."""

    URL_PATTERNS = ["parabank"]
    DEFAULT_MAX_STEPS = 35

    # Default credentials (should be overridden by persona/scenario)
    DEFAULT_USERNAME = "john"
    DEFAULT_PASSWORD = "demo"

    def build_strategy(self, start_url: str) -> str:
        """Build ParaBank-specific navigation strategy."""
        credentials = self.get_credentials()
        username = credentials.get("username", self.DEFAULT_USERNAME)
        password = credentials.get("password", self.DEFAULT_PASSWORD)

        vitesse = self.user.get("vitesse_navigation", "normale")
        patience_sec = self.user.get("patience_attente_sec", 15)
        device = self.user.get("device", "desktop")
        persona_id = self.user.get("id", "unknown")
        persona_nom = self.user.get("nom", "Test User")

        # Split name for registration fallback
        name_parts = persona_nom.strip().split()
        firstname = name_parts[0] if name_parts else "Test"
        lastname = name_parts[-1] if len(name_parts) > 1 else "User"

        # Determine feature from scenario
        scenario_name = str((self.scenario or {}).get("name", "")).lower()
        scenario_desc = str((self.scenario or {}).get("description", "")).lower()

        if "bill" in scenario_name or "bill" in scenario_desc:
            return self._build_billpay_strategy(
                persona_id, persona_nom, firstname, lastname,
                username, password, device, vitesse, patience_sec
            )
        elif "transfer" in scenario_name or "transfer" in scenario_desc:
            if vitesse == "rapide":
                return self._build_transfer_rapide_strategy(
                    persona_id, persona_nom, firstname, lastname,
                    username, password, device, patience_sec
                )
            else:
                return self._build_transfer_prudent_strategy(
                    persona_id, persona_nom, firstname, lastname,
                    username, password, device, patience_sec
                )
        elif "transaction" in scenario_name or "transaction" in scenario_desc:
            return self._build_transactions_strategy(
                persona_id, persona_nom, firstname, lastname,
                username, password, device, patience_sec
            )
        else:
            # Default to transfer
            if vitesse == "rapide":
                return self._build_transfer_rapide_strategy(
                    persona_id, persona_nom, firstname, lastname,
                    username, password, device, patience_sec
                )
            else:
                return self._build_transfer_prudent_strategy(
                    persona_id, persona_nom, firstname, lastname,
                    username, password, device, patience_sec
                )

    def _build_billpay_strategy(self, persona_id, persona_nom, firstname, lastname,
                                 username, password, device, vitesse, patience) -> str:
        """Bill pay strategy."""
        speed_desc = "IMPATIENT" if vitesse == "rapide" else "NORMAL"
        return (
            f"PERSONA PROFILE ({persona_id} - {speed_desc} on Parabank):\n"
            f"  Login: {username}\n"
            f"  Full Name: {persona_nom}\n"
            f"  Feature: BILL PAY\n\n"
            "STRATEGY — follow IN ORDER:\n"
            f"Step 1: browser_navigate to start URL\n"
            "Step 2: browser_snapshot to see the login form\n"
            f"Step 3: browser_type username field with '{username}'\n"
            f"Step 4: browser_type password field with '{password}'\n"
            "Step 5: browser_click the Login button\n"
            "Step 6: browser_snapshot to check login result\n"
            "Step 6b: IF LOGIN FAILED:\n"
            "    - Click 'Register' link\n"
            f"    - Fill: First='{firstname}', Last='{lastname}', Username='{username}', Password='{password}'\n"
            "    - Click Register, then continue\n"
            "Step 7: Navigate to Bill Pay page\n"
            "Step 8: browser_snapshot to see the Bill Pay form\n"
            "Step 9-17: Fill payee information:\n"
            "        Payee='Electric Company', Address='123 Power St', City='TestCity',\n"
            "        State='TS', Zip='12345', Phone='555-1234', Account='12345', Amount='50'\n"
            "Step 18: browser_click 'Send Payment' button\n"
            "Step 19: browser_snapshot to see confirmation\n"
            "Step 20: DONE — bill payment completed\n\n"
            "RULES:\n"
            "- Use simple test values for payee info\n"
            "- DONE as soon as payment confirmation appears\n"
        )

    def _build_transfer_rapide_strategy(self, persona_id, persona_nom, firstname, lastname,
                                          username, password, device, patience) -> str:
        """Fast transfer strategy."""
        return (
            f"PERSONA PROFILE ({persona_id} - IMPATIENT on Parabank):\n"
            f"  Login: {username}\n"
            f"  Full Name: {persona_nom}\n"
            f"  Feature: QUICK TRANSFER\n\n"
            "STRATEGY — follow IN ORDER, FAST (max 15 steps):\n"
            f"Step 1: browser_navigate to start URL\n"
            "Step 2: browser_snapshot to see login form\n"
            f"Step 3: browser_type username with '{username}'\n"
            f"Step 4: browser_type password with '{password}'\n"
            "Step 5: browser_click Login button\n"
            "Step 6: browser_snapshot to check result\n"
            "Step 6b: IF LOGIN FAILED:\n"
            "    - Click Register, fill quickly with persona name\n"
            "    - Click Register, continue\n"
            "Step 7: Navigate to Transfer Funds page\n"
            "Step 8: browser_type amount field with '5'\n"
            "Step 9: Use browser_evaluate to select first FROM account\n"
            "Step 10: Use browser_evaluate to select second TO account\n"
            "Step 11: browser_click Transfer button\n"
            "Step 12: DONE — transfer initiated\n\n"
            "RULES:\n"
            "- You are IMPATIENT — do everything fast\n"
            "- IF LOGIN FAILS: Register quickly, then continue\n"
            "- Use browser_evaluate to set dropdowns quickly\n"
        )

    def _build_transfer_prudent_strategy(self, persona_id, persona_nom, firstname, lastname,
                                           username, password, device, patience) -> str:
        """Careful transfer strategy."""
        return (
            f"PERSONA PROFILE ({persona_id} - PRUDENT on Parabank):\n"
            f"  Login: {username}\n"
            f"  Full Name: {persona_nom}\n"
            f"  Feature: TRANSFER FUNDS (with verification)\n\n"
            "STRATEGY — follow IN ORDER, CAREFULLY:\n"
            f"Step 1: browser_navigate to start URL\n"
            "Step 2: browser_snapshot to see login form\n"
            f"Step 3: browser_type username with '{username}'\n"
            f"Step 4: browser_type password with '{password}'\n"
            "Step 5: browser_click Login button\n"
            "Step 6: browser_snapshot to check result\n"
            "Step 6b: IF LOGIN FAILED:\n"
            "    - Click 'Register' link\n"
            f"    - Fill: First='{firstname}', Last='{lastname}', Username='{username}'\n"
            "    - Click Register, wait for confirmation\n"
            "Step 7: CAREFULLY note ALL account names and balances\n"
            "Step 8: browser_click on first account with positive balance\n"
            "Step 9: browser_snapshot to see transaction history\n"
            "Step 10: browser_navigate_back to accounts overview\n"
            "Step 11: Navigate to Transfer Funds page\n"
            "Step 12: browser_snapshot to see transfer form\n"
            "Step 13: browser_type amount field with '10' (smallest safe amount)\n"
            "Step 14: Use browser_evaluate to select FROM account with POSITIVE balance\n"
            "Step 15: Use browser_evaluate to select DIFFERENT TO account\n"
            "Step 16: VERIFY from and to accounts are DIFFERENT\n"
            "Step 17: browser_click Transfer button\n"
            "Step 18: browser_snapshot to see confirmation\n"
            "Step 19: VERIFY confirmation shows correct amount and accounts\n"
            "Step 20: DONE — report transfer confirmation\n\n"
            "RULES:\n"
            "- You are PRUDENT — verify EVERYTHING before proceeding\n"
            "- ALWAYS check balances BEFORE transferring\n"
            "- Transfer SMALLEST possible amount (10)\n"
            "- VERIFY confirmation page shows correct details\n"
        )

    def _build_transactions_strategy(self, persona_id, persona_nom, firstname, lastname,
                                      username, password, device, patience) -> str:
        """Transaction analysis strategy."""
        return (
            f"PERSONA PROFILE ({persona_id} - ANALYTICAL on Parabank):\n"
            f"  Login: {username}\n"
            f"  Full Name: {persona_nom}\n"
            f"  Feature: FIND TRANSACTIONS\n\n"
            "STRATEGY — follow IN ORDER, ANALYTICALLY:\n"
            f"Step 1: browser_navigate to start URL\n"
            "Step 2: browser_snapshot to see login form\n"
            f"Step 3: browser_type username with '{username}'\n"
            f"Step 4: browser_type password with '{password}'\n"
            "Step 5: browser_click Login button\n"
            "Step 6: browser_snapshot to check result\n"
            "Step 6b: IF LOGIN FAILED: Register with persona name, then continue\n"
            "Step 7: ANALYZE all account balances\n"
            "Step 8: browser_click on first account to see Account Activity\n"
            "Step 9: browser_snapshot to see transaction list\n"
            "Step 10: ANALYZE transactions — note dates, amounts, types\n"
            "Step 11: Click 'Find Transactions' link in left menu\n"
            "Step 12: browser_snapshot to see Find Transactions form\n"
            "Step 13: Use browser_evaluate to select account\n"
            "Step 14: browser_type in Amount field with '100'\n"
            "Step 15: browser_click 'Find Transactions' button\n"
            "Step 16: browser_snapshot to see search results\n"
            "Step 17: ANALYZE results — verify transactions match criteria\n"
            "Step 18: DONE — report findings\n\n"
            "RULES:\n"
            "- You are ANALYTICAL — examine all data carefully\n"
            "- Take notes on account balances and transaction patterns\n"
            "- Report detailed findings at the end\n"
        )

    def get_site_rules(self) -> str:
        """Get ParaBank-specific rules."""
        credentials = self.get_credentials()
        username = credentials.get("username", self.DEFAULT_USERNAME)
        password = credentials.get("password", self.DEFAULT_PASSWORD)

        return (
            "PARABANK RULES:\n"
            "1. Login form is on homepage left sidebar\n"
            "2. Username field: textbox labeled 'Username'\n"
            "3. Password field: textbox labeled 'Password'\n"
            f"4. Credentials: username='{username}', password='{password}'\n"
            "5. After login → accounts overview shows balances\n"
            "6. Transfer Funds link is in left sidebar menu\n"
            "7. Transfer form has: From (select), To (select), Amount (input)\n"
            "8. After transfer → confirmation page shows transaction ID\n"
            "9. ALWAYS use browser_snapshot before browser_type/click to get fresh refs\n"
            "10. If login fails: click 'Register' link to create account\n"
            "11. ACTION_INPUT must be valid JSON\n"
            "12. Available features: Transfer Funds, Bill Pay, Find Transactions, Account Activity\n"
        )

    def get_selectors(self) -> Dict[str, str]:
        """Get ParaBank-specific selectors."""
        return {
            "username_input": "input[name='username']",
            "password_input": "input[type='password']",
            "login_button": "input[type='submit'][value='Log In']",
            "register_link": "a[href='register.htm']",
            "from_account": "#fromAccountId",
            "to_account": "#toAccountId",
            "transfer_button": "input[type='submit'][value='Transfer']",
        }

    def get_urls(self) -> Dict[str, str]:
        """Get ParaBank-specific URLs."""
        return {
            "homepage": "/parabank/index.htm",
            "register": "/parabank/register.htm",
            "transfer": "/parabank/transfer.htm",
            "billpay": "/parabank/billpay.htm",
            "transactions": "/parabank/findTransactions.htm",
            "activity": "/parabank/activity.htm",
        }
