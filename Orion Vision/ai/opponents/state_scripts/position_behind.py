"""Approach the safe contact point behind a slow puck."""

from __future__ import annotations

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from core.coordinate_contract import MALLET_PUCK_COLLISION_DISTANCE_M
from ._common import behind_target, move_to


class PositionBehindStateOpponent(BaseOpponent):
    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        del puck_vel, field_length, field_width, mallet_radius
        puck = np.asarray(puck_pos, dtype=np.float64).reshape(2)
        mallet = np.asarray(opponent_pos, dtype=np.float64).reshape(2)
        target = behind_target(puck)
        if np.linalg.norm(target - mallet) < 0.08:
            return np.zeros(2, dtype=np.float64)
        return move_to(mallet, target)
