"""Get around a puck near a side wall, then push it inward."""

from __future__ import annotations

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from core.coordinate_contract import MALLET_PUCK_COLLISION_DISTANCE_M
from ._common import behind_target, clamp_target, move_to


class SidewallStateOpponent(BaseOpponent):
    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        del field_length, mallet_radius
        puck = np.asarray(puck_pos, dtype=np.float64).reshape(2)
        mallet = np.asarray(opponent_pos, dtype=np.float64).reshape(2)
        side = 1.0 if puck[1] >= 0.0 else -1.0
        target = behind_target(puck, lateral_offset=-side * 0.04)
        if np.linalg.norm(target - mallet) > 0.10:
            return move_to(mallet, target)
        return np.asarray([0.85, -side * 0.45], dtype=np.float64)
