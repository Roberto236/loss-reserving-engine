"""Offline stochastic claims-reserving engine for loss triangles."""

from .chainladder import ChainLadderResult, age_to_age_factors, chain_ladder, link_ratios
from .datasets import taylor_ashe
from .mack import MackResult, mack, mack_sigma2
from .synthetic import SyntheticTriangle, default_pattern, generate_triangle
from .triangle import Triangle

__version__ = "0.1.0"

__all__ = [
    "Triangle",
    "ChainLadderResult",
    "chain_ladder",
    "age_to_age_factors",
    "link_ratios",
    "MackResult",
    "mack",
    "mack_sigma2",
    "taylor_ashe",
    "SyntheticTriangle",
    "generate_triangle",
    "default_pattern",
]
