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
        half_length = ctx.field_length / 2.0
        half_width = ctx.field_width / 2.0
        corner_margin = config.corner_margin_m
        is_stationary_corner = (
            ctx.predicted_puck[0] <= -half_length + corner_margin
            and abs(ctx.predicted_puck[1]) >= half_width - corner_margin
            and float(np.linalg.norm(ctx.puck_velocity)) <= config.slow_puck_speed_mps
        )
        if not is_stationary_corner:
            # CornerClearOpponent can be used as a standalone profile. When
            # there is no stationary corner puck, hold the current position.
            self.phase = CornerClearPhase.APPROACH_AROUND
            self.waypoint = ctx.mallet.copy()
            return StateOutput(ctx.mallet.copy())

        wall_sign = 1.0 if ctx.puck[1] >= 0.0 else -1.0
        lateral_clearance = half_width - config.plc_edge_margin_m - ctx.mallet_radius
        puck_to_wall = half_width - abs(float(ctx.predicted_puck[1]))
        can_get_behind = puck_to_wall >= (
            ctx.mallet_radius + config.puck_radius_m + config.plc_edge_margin_m
        )
        wall_target_y = wall_sign * lateral_clearance
        goal_center = np.asarray(
            [-half_length + config.defend_line_from_goal_m, 0.0], dtype=np.float64
        )
        side_target_y = float(
            np.clip(ctx.predicted_puck[1], -lateral_clearance, lateral_clearance)
        )
        behind_y = float(ctx.predicted_puck[1]) - wall_sign * (
            ctx.mallet_radius + config.puck_radius_m + config.plc_edge_margin_m
        )
        behind_y = float(np.clip(behind_y, -lateral_clearance, lateral_clearance))

        if self.phase is CornerClearPhase.APPROACH_AROUND:
            # First stand in the centre in front of our own goal.
            target = goal_center
        elif self.phase is CornerClearPhase.GET_BEHIND:
            # Move sideways to the puck's wall side before moving forward.
            target = np.asarray([goal_center[0], side_target_y], dtype=np.float64)
        elif self.phase is CornerClearPhase.ALIGN_SIDE:
            # Try to enter the gap between the wall and puck.
            target = np.asarray(
                [ctx.predicted_puck[0], behind_y if can_get_behind else wall_target_y],
                dtype=np.float64,
            )
        elif self.phase is CornerClearPhase.PUSH_OUT:
            # Push forward along the table.
            target = np.asarray(
                [
                    ctx.predicted_puck[0] + config.corner_waypoint_offset_m,
                    behind_y if can_get_behind else wall_target_y,
                ],
                dtype=np.float64,
            )
        else:
            target = np.asarray(
                [ctx.predicted_puck[0] + 0.18, ctx.predicted_puck[1] * 0.5],
                dtype=np.float64,
            )

        self.waypoint = target.copy()

        distance = float(np.linalg.norm(ctx.mallet - self.waypoint))
        if distance <= config.target_tolerance_m:
            if self.phase is CornerClearPhase.APPROACH_AROUND:
                self.phase = CornerClearPhase.GET_BEHIND
            elif self.phase is CornerClearPhase.GET_BEHIND:
                self.phase = CornerClearPhase.ALIGN_SIDE
            elif self.phase is CornerClearPhase.ALIGN_SIDE:
                self.phase = CornerClearPhase.PUSH_OUT
            elif self.phase is CornerClearPhase.PUSH_OUT:
                self.phase = CornerClearPhase.EXIT
            elif self.phase is CornerClearPhase.EXIT:
                # Reset immediately so a puck that was not cleared gets a
                # fresh attempt on the next control cycle.
                self.phase = CornerClearPhase.APPROACH_AROUND
                self.waypoint = None

        if self.phase is CornerClearPhase.EXIT:
            target = np.asarray(
                [ctx.predicted_puck[0] + 0.18, ctx.predicted_puck[1] * 0.5], dtype=np.float64
            )
            self.waypoint = target.copy()
        return StateOutput(target)

