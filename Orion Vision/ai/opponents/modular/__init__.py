"""Modular finite-state scripted opponent."""

from .config import ModularConfig
from .controller import ModularOpponent
from .states import CornerClearPhase, ModularState, StrikePhase

__all__ = [
    "CornerClearPhase",
    "ModularConfig",
    "ModularOpponent",
    "ModularState",
    "StrikePhase",
]
