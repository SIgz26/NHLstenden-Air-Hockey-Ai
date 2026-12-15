"""Move to the predicted crossing point of an incoming puck."""

from __future__ import annotations

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from core.coordinate_contract import MALLET_PUCK_COLLISION_DISTANCE_M, ROBOT_LENGTH_BOUNDS_M
from ._common import track_line


class InterceptStateOpponent(BaseOpponent):
    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        del field_width, mallet_radius
        puck = np.asarray(puck_pos, dtype=np.float64).reshape(2)
        line_x = min(
            -float(field_length) / 2.0 + 0.35,
            puck[0] - MALLET_PUCK_COLLISION_DISTANCE_M * 0.5,
        )
        line_x = max(ROBOT_LENGTH_BOUNDS_M[0], line_x)
        return track_line(puck, puck_vel, line_x, opponent_pos)
