"""Corner-clear behavior with a safe waypoint and wall-side fallback."""

from __future__ import annotations

import numpy as np

from .config import ModularConfig
from .states import CornerClearPhase, OpponentContext, StateOutput


class CornerClearState:
    def __init__(self) -> None:
        self.phase = CornerClearPhase.APPROACH_AROUND
        self.waypoint: np.ndarray | None = None

    def output(self, ctx: OpponentContext, config: ModularConfig) -> StateOutput:
        half_width = ctx.field_width / 2.0
        wall_sign = 1.0 if ctx.puck[1] >= 0.0 else -1.0
        inward = -wall_sign
        lateral_clearance = half_width - config.plc_edge_margin_m - ctx.mallet_radius
        puck_to_wall = half_width - abs(float(ctx.predicted_puck[1]))
        can_get_behind = puck_to_wall >= (
            ctx.mallet_radius + config.puck_radius_m + config.plc_edge_margin_m
        )

        if self.waypoint is None:
            if can_get_behind:
                self.waypoint = np.asarray(
                    [
                        ctx.predicted_puck[0] + config.corner_waypoint_offset_m,
                        np.clip(
                            ctx.predicted_puck[1] + inward * config.corner_waypoint_offset_m,
                            -lateral_clearance,
                            lateral_clearance,
                        ),
                    ],
                    dtype=np.float64,
                )
            else:
                self.waypoint = np.asarray(
                    [ctx.predicted_puck[0], inward * lateral_clearance], dtype=np.float64
                )

        distance = float(np.linalg.norm(ctx.mallet - self.waypoint))
        if distance <= config.target_tolerance_m:
            if self.phase is CornerClearPhase.APPROACH_AROUND:
                self.phase = CornerClearPhase.GET_BEHIND
            elif self.phase is CornerClearPhase.GET_BEHIND:
                self.phase = CornerClearPhase.PUSH_OUT
            elif self.phase is CornerClearPhase.PUSH_OUT:
                self.phase = CornerClearPhase.EXIT

        if self.phase is CornerClearPhase.PUSH_OUT and not can_get_behind:
            target = np.asarray(
                [ctx.predicted_puck[0], inward * lateral_clearance], dtype=np.float64
            )
        elif self.phase is CornerClearPhase.EXIT:
            target = np.asarray(
                [ctx.predicted_puck[0] + 0.18, ctx.predicted_puck[1] * 0.5], dtype=np.float64
            )
        else:
            target = self.waypoint
        return StateOutput(target)

