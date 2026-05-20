"""
Strategy Registry Module
Dispatches site-specific strategies based on URL patterns.
"""

from typing import Dict, List, Any, Optional, Type
from .base import SiteStrategy
from .generic import GenericStrategy
from .booking import BookingStrategy
from .parabank import ParabankStrategy
from .demoblaze import DemoblazeStrategy
from .wallstreet import WallStreetStrategy

# Registry of strategy classes
STRATEGIES: List[Type[SiteStrategy]] = [
    BookingStrategy,
    DemoblazeStrategy,
    ParabankStrategy,
    WallStreetStrategy,
    GenericStrategy,  # Always last - catches all
]


def get_strategy(
    url: str,
    user: Dict[str, Any],
    scenario: Optional[Dict[str, Any]] = None,
) -> SiteStrategy:
    """
    Get the appropriate strategy for the given URL.

    Args:
        url: The starting URL for navigation
        user: Persona dictionary
        scenario: Optional scenario dictionary

    Returns:
        SiteStrategy instance for the URL
    """
    for strategy_class in STRATEGIES:
        # Create instance to check if it applies
        instance = strategy_class(user, scenario)
        if instance.should_apply(url):
            return instance

    # Fallback to generic (should never reach here since GenericStrategy catches all)
    return GenericStrategy(user, scenario)


def get_strategy_by_name(name: str) -> Optional[Type[SiteStrategy]]:
    """
    Get a strategy class by its name.

    Args:
        name: Strategy name (e.g., 'booking', 'parabank')

    Returns:
        Strategy class or None if not found
    """
    name_lower = name.lower()
    for strategy_class in STRATEGIES:
        if strategy_class.__name__.lower().replace('strategy', '') == name_lower:
            return strategy_class
    return None


def list_strategies() -> List[str]:
    """
    List all registered strategy names.

    Returns:
        List of strategy names
    """
    return [cls.__name__.replace('Strategy', '').lower() for cls in STRATEGIES]


def register_strategy(strategy_class: Type[SiteStrategy], position: int = -1) -> None:
    """
    Register a new strategy class.

    Args:
        strategy_class: The strategy class to register
        position: Position in list (-1 for end, 0 for beginning)
    """
    if position == -1:
        STRATEGIES.append(strategy_class)
    else:
        STRATEGIES.insert(position, strategy_class)
