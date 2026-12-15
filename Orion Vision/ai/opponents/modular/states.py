"""Shared types for the modular scripted opponent states."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np


class ModularState(Enum):
    DEFEND = auto()
    RECEIVE = auto()
    CORNER_CLEAR = auto()
    STRIKE = auto()


class CornerClearPhase(Enum):
    APPROACH_AROUND = auto()
    GET_BEHIND = auto()
    ALIGN_SIDE = auto()
    PUSH_OUT = auto()
    EXIT = auto()


class StrikePhase(Enum):
    APPROACH = auto()
    HIT = auto()
    FINISHED = auto()


@dataclass
class OpponentContext:
    puck: np.ndarray
    predicted_puck: np.ndarray
    puck_velocity: np.ndarray
    mallet: np.ndarray
    field_length: float
    field_width: float
    mallet_radius: float
    now: float


@dataclass
class StateOutput:
    target: np.ndarray
    speed_cap: float | None = None

