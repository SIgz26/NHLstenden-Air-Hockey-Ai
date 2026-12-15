"""Adapt Live View's positive-own-goal coordinates to state-script axes."""

from __future__ import annotations

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from .controller import StateScriptOpponent


class LiveStateScriptOpponent(BaseOpponent):
    """Use StateScriptOpponent in the live worker's coordinate convention."""

    def __init__(self) -> None:
        self.controller = StateScriptOpponent()

    @property
    def state_name(self) -> str:
        return self.controller.state_name

    @property
    def active_zones(self) -> tuple[str, ...]:
        return self.controller.active_zones

    @property
    def dwell_time_s(self) -> float:
        return self.controller.dwell_time_s

    @property
    def active_script_name(self) -> str:
        return self.controller.active_script_name

    def reset(self) -> None:
        self.controller.reset()

    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        puck = np.asarray(puck_pos, dtype=np.float64).reshape(2).copy()
        velocity = np.asarray(puck_vel, dtype=np.float64).reshape(2).copy()
        mallet = np.asarray(opponent_pos, dtype=np.float64).reshape(2).copy()
        puck[0] *= -1.0
        velocity[0] *= -1.0
        mallet[0] *= -1.0
        desired = self.controller.get_action(
            puck, velocity, mallet, field_length, field_width, mallet_radius
        )
        desired = np.asarray(desired, dtype=np.float64).reshape(2).copy()
        desired[0] *= -1.0
        return desired
