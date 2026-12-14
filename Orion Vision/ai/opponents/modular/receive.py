"""Receive behavior: intercept an incoming puck and damp it near impact."""

from __future__ import annotations

import numpy as np

from .config import ModularConfig
from .defend import DefendState
from .states import OpponentContext, StateOutput


class ReceiveState:
    def output(self, ctx: OpponentContext, config: ModularConfig) -> StateOutput:
        speed_toward_goal = max(0.0, -float(ctx.puck_velocity[0]))
        if speed_toward_goal <= 1e-6:
            return DefendState().output(ctx, config)
        time_to_line = max(0.0, (ctx.mallet[0] - ctx.puck[0]) / speed_toward_goal)
        prediction = min(config.receive_prediction_s, time_to_line)
        target = ctx.predicted_puck.copy()
        if prediction < config.puck_prediction_time_s:
            target = ctx.puck + ctx.puck_velocity * prediction
        distance = float(np.linalg.norm(ctx.puck - ctx.mallet))
        if distance <= config.receive_impact_window_m:
            target[0] = ctx.puck[0] - config.receive_damping_distance_m
        return StateOutput(target)

