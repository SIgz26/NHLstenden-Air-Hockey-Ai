"""Track the puck on a safe defensive line."""

from __future__ import annotations

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from ._common import track_line


class DefendStateOpponent(BaseOpponent):
    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        del field_width, mallet_radius
        line_x = -float(field_length) / 2.0 + 0.22
        return track_line(puck_pos, puck_vel, line_x, opponent_pos)


class HoldLineStateOpponent(BaseOpponent):
    """Stay farther forward while the puck is near the center line."""

    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        del field_width, mallet_radius
        line_x = -float(field_length) / 2.0 + 0.35
        return track_line(puck_pos, puck_vel, line_x, opponent_pos)
