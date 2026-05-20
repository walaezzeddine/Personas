"""
Site Strategies Package
Externalizes site-specific navigation strategies from persona_agent.py
"""

from .base import SiteStrategy
from .registry import get_strategy
from .generic import GenericStrategy
from .booking import BookingStrategy
from .parabank import ParabankStrategy
from .demoblaze import DemoblazeStrategy
from .wallstreet import WallStreetStrategy

__all__ = [
    'SiteStrategy',
    'get_strategy',
    'GenericStrategy',
    'BookingStrategy',
    'ParabankStrategy',
    'DemoblazeStrategy',
    'WallStreetStrategy',
]
