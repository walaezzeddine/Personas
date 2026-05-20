"""
Base Site Strategy Module
Abstract base class for all site-specific navigation strategies.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class SiteStrategy(ABC):
    """
    Abstract base class for site-specific navigation strategies.

    Each strategy encapsulates:
    - Strategy text (step-by-step navigation instructions)
    - Site rules (constraints and best practices)
    - Max steps allowed
    - URL patterns for detection
    """

    # URL patterns that trigger this strategy
    URL_PATTERNS: list[str] = []

    # Default max steps for this site type
    DEFAULT_MAX_STEPS: int = 30

    def __init__(self, user: Dict[str, Any], scenario: Optional[Dict[str, Any]] = None):
        """
        Initialize strategy with persona and scenario context.

        Args:
            user: Persona dictionary with traits and credentials
            scenario: Scenario dictionary with objectives and constraints
        """
        self.user = user
        self.scenario = scenario or {}

    @abstractmethod
    def build_strategy(self, start_url: str) -> str:
        """
        Build the navigation strategy text for this site.

        Args:
            start_url: The URL where navigation begins

        Returns:
            Multi-line strategy text with step-by-step instructions
        """
        pass

    @abstractmethod
    def get_site_rules(self) -> str:
        """
        Get site-specific rules and constraints.

        Returns:
            Multi-line rules text
        """
        pass

    def get_max_steps(self) -> int:
        """
        Get maximum steps allowed for this site type.

        Returns:
            Integer max steps
        """
        # Check scenario for override
        scenario_max = self.scenario.get("max_steps")
        if scenario_max:
            try:
                return int(scenario_max)
            except (ValueError, TypeError):
                pass

        # Check persona for patience-based adjustment
        patience = self.user.get("patience_attente_sec", 15)
        vitesse = self.user.get("vitesse_navigation", "normale")

        # Base from site type
        base = self.DEFAULT_MAX_STEPS

        # Adjust based on persona traits
        if vitesse == "lente":
            base = int(base * 1.5)  # Slower users need more steps
        elif vitesse == "rapide":
            base = int(base * 0.7)  # Faster users need fewer steps

        # High patience users can handle more complex flows
        if patience >= 25:
            base = min(base + 10, 60)

        return base

    def get_credentials(self) -> Dict[str, str]:
        """
        Get login credentials for this site.

        Returns:
            Dictionary with username/password keys
        """
        # Priority: persona > scenario > defaults
        credentials = {}

        # From persona
        persona_creds = self.user.get("credentials", {})
        if persona_creds.get("username"):
            credentials["username"] = str(persona_creds["username"])
        if persona_creds.get("password"):
            credentials["password"] = str(persona_creds["password"])

        # From scenario (override)
        scenario_ctx = self.scenario.get("context", {})
        if scenario_ctx.get("username"):
            credentials["username"] = str(scenario_ctx["username"])
        if scenario_ctx.get("password"):
            credentials["password"] = str(scenario_ctx["password"])

        return credentials

    def get_selectors(self) -> Dict[str, str]:
        """
        Get site-specific selectors.

        Returns:
            Dictionary mapping selector names to CSS/XPath selectors
        """
        return {}

    def get_urls(self) -> Dict[str, str]:
        """
        Get site-specific URLs.

        Returns:
            Dictionary mapping URL names to paths
        """
        return {}

    def should_apply(self, url: str) -> bool:
        """
        Check if this strategy should apply to the given URL.

        Args:
            url: The URL to check

        Returns:
            True if this strategy matches the URL
        """
        url_lower = url.lower()
        return any(pattern in url_lower for pattern in self.URL_PATTERNS)

    def _format_persona_context(self) -> str:
        """Format persona traits into context string."""
        vitesse = self.user.get("vitesse_navigation", "normale")
        sensibilite = self.user.get("sensibilite_prix", "normale")
        tolerance = self.user.get("tolerance_erreurs", "normale")
        patience = self.user.get("patience_attente_sec", 15)
        device = self.user.get("device", "desktop")
        persona_id = self.user.get("id", "unknown")
        persona_nom = self.user.get("nom", "Unknown")

        return (
            f"PERSONA PROFILE ({persona_id} - {persona_nom}):\n"
            f"  device={device}, vitesse={vitesse}, patience={patience}s\n"
            f"  sensibilite_prix={sensibilite}, tolerance_erreurs={tolerance}\n"
        )
