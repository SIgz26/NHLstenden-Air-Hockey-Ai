"""Modular finite-state scripted opponent."""

from .config import ModularConfig
from .controller import ModularOpponent
from .profiles import (
    CornerClearOpponent,
    DefendOpponent,
    ReceiveOpponent,
    StrikeOpponent,
)
from .states import CornerClearPhase, ModularState, StrikePhase

__all__ = [
    "CornerClearPhase",
    "ModularConfig",
    "ModularOpponent",
    "ModularState",
    "DefendOpponent",
    "ReceiveOpponent",
    "CornerClearOpponent",
    "StrikeOpponent",
    "StrikePhase",
]
