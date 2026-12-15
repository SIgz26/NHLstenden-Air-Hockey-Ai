"""Track the puck on a safe defensive line."""

from __future__ import annotations

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from ai.opponents.modular.config import ModularConfig
from ai.opponents.modular.states import OpponentContext, StateOutput
from ._common import track_line


class DefendState:
    """Keep the mallet on the configured defensive line."""

    def output(self, ctx: OpponentContext, config: ModularConfig) -> StateOutput:
        half_length = ctx.field_length / 2.0
        target = np.asarray(
            [
                -half_length + config.defend_line_from_goal_m,
                np.clip(
                    ctx.predicted_puck[1],
                    -config.goal_half_width_m + config.python_edge_margin_m,
                    config.goal_half_width_m - config.python_edge_margin_m,
                ),
            ],
            dtype=np.float64,
        )
        return StateOutput(target)


class DefendStateOpponent(BaseOpponent):
    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        config = ModularConfig()
        puck = np.asarray(puck_pos, dtype=np.float64).reshape(2)
        velocity = np.asarray(puck_vel, dtype=np.float64).reshape(2)
        mallet = np.asarray(opponent_pos, dtype=np.float64).reshape(2)
        prediction_time = float(
            np.clip(config.puck_prediction_time_s, 0.0, config.max_prediction_time_s)
        )
        predicted_puck = np.asarray(
            [
                np.clip(puck[0] + velocity[0] * prediction_time, -field_length / 2.0, field_length / 2.0),
                np.clip(puck[1] + velocity[1] * prediction_time, -field_width / 2.0, field_width / 2.0),
            ],
            dtype=np.float64,
        )
        ctx = OpponentContext(
            puck=puck,
            predicted_puck=predicted_puck,
            puck_velocity=velocity,
            mallet=mallet,
            field_length=float(field_length),
            field_width=float(field_width),
            mallet_radius=float(mallet_radius),
            now=0.0,
        )
        target = DefendState().output(ctx, config).target
        error = target - mallet
        return np.asarray(
            [np.clip(error[0] * 4.0, -1.2, 1.4), np.clip(error[1] * 4.0, -1.2, 1.2)],
            dtype=np.float64,
        )


class HoldLineStateOpponent(BaseOpponent):
    """Stay farther forward while the puck is near the center line."""

    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        del field_width, mallet_radius
        line_x = -float(field_length) / 2.0 + 0.35
        return track_line(puck_pos, puck_vel, line_x, opponent_pos)

    
