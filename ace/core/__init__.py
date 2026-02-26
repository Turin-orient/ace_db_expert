"""
Core module for ACE system.
Contains the three main agent classes: Generator, Reflector, and Curator.
Also contains Dynamic variants that use the multi-tier DynamicPlaybook.
"""

from .generator import Generator
from .reflector import Reflector
from .curator import Curator
from .bulletpoint_analyzer import BulletpointAnalyzer, DEDUP_AVAILABLE
from .dynamic_generator import DynamicGenerator
from .dynamic_curator import DynamicCurator

__all__ = [
    'Generator', 'Reflector', 'Curator',
    'BulletpointAnalyzer', 'DEDUP_AVAILABLE',
    'DynamicGenerator', 'DynamicCurator',
]