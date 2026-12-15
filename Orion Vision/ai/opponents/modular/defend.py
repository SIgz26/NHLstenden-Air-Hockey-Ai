"""Defend behavior: hold the goal line and track the puck laterally."""

from __future__ import annotations

import numpy as np

from .config import ModularConfig
from .states import OpponentContext, StateOutput


class DefendState:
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

