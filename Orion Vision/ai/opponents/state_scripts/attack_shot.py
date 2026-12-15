"""Drive through a puck toward the opposite goal."""

from __future__ import annotations

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from core.coordinate_contract import MALLET_PUCK_COLLISION_DISTANCE_M


class AttackShotStateOpponent(BaseOpponent):
    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        del puck_vel, field_width, mallet_radius
        puck = np.asarray(puck_pos, dtype=np.float64).reshape(2)
        mallet = np.asarray(opponent_pos, dtype=np.float64).reshape(2)
        goal = np.asarray([float(field_length) / 2.0, 0.0], dtype=np.float64)
        direction = goal - puck
        direction /= max(float(np.linalg.norm(direction)), 1e-6)
        contact = puck - direction * (MALLET_PUCK_COLLISION_DISTANCE_M * 0.5)
        lateral = float(np.clip((contact[1] - mallet[1]) * 6.0 + direction[1] * 0.6, -0.85, 0.85))
        return np.asarray([1.0, lateral], dtype=np.float64)
