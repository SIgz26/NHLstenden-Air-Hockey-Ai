"""Independent behavior states for the modular scripted opponent."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from .config import ModularConfig


class ModularState(Enum):
    DEFEND = auto()
    RECEIVE = auto()
    CORNER_CLEAR = auto()
    STRIKE = auto()


class CornerClearPhase(Enum):
    APPROACH_AROUND = auto()
    GET_BEHIND = auto()
    PUSH_OUT = auto()
    EXIT = auto()


class StrikePhase(Enum):
    APPROACH = auto()
    HIT = auto()
    FINISHED = auto()


@dataclass
class OpponentContext:
    puck: np.ndarray
    puck_velocity: np.ndarray
    mallet: np.ndarray
    field_length: float
    field_width: float
    mallet_radius: float
    now: float


@dataclass
class StateOutput:
    target: np.ndarray
    speed_cap: float | None = None


class DefendState:
    def output(self, ctx: OpponentContext, config: ModularConfig) -> StateOutput:
        half_length = ctx.field_length / 2.0
        target = np.asarray(
            [
                -half_length + config.defend_line_from_goal_m,
                np.clip(
                    ctx.puck[1],
                    -config.goal_half_width_m + config.python_edge_margin_m,
                    config.goal_half_width_m - config.python_edge_margin_m,
                ),
            ],
            dtype=np.float64,
        )
        return StateOutput(target)


class ReceiveState:
    def output(self, ctx: OpponentContext, config: ModularConfig) -> StateOutput:
        speed_toward_goal = max(0.0, -float(ctx.puck_velocity[0]))
        if speed_toward_goal <= 1e-6:
            return DefendState().output(ctx, config)
        time_to_line = max(0.0, (ctx.mallet[0] - ctx.puck[0]) / speed_toward_goal)
        prediction = min(config.receive_prediction_s, time_to_line)
        target = ctx.puck + ctx.puck_velocity * prediction
        distance = float(np.linalg.norm(ctx.puck - ctx.mallet))
        if distance <= config.receive_impact_window_m:
            target[0] = ctx.puck[0] - config.receive_damping_distance_m
        return StateOutput(target)


class CornerClearState:
    def __init__(self) -> None:
        self.phase = CornerClearPhase.APPROACH_AROUND
        self.waypoint: np.ndarray | None = None

    def output(self, ctx: OpponentContext, config: ModularConfig) -> StateOutput:
        half_width = ctx.field_width / 2.0
        wall_sign = 1.0 if ctx.puck[1] >= 0.0 else -1.0
        inward = -wall_sign
        lateral_clearance = half_width - config.plc_edge_margin_m - ctx.mallet_radius
        puck_to_wall = half_width - abs(float(ctx.puck[1]))
        can_get_behind = puck_to_wall >= ctx.mallet_radius + config.puck_radius_m + config.plc_edge_margin_m

        if self.waypoint is None:
            if can_get_behind:
                self.waypoint = np.asarray(
                    [
                        ctx.puck[0] + config.corner_waypoint_offset_m,
                        np.clip(
                            ctx.puck[1] + inward * config.corner_waypoint_offset_m,
                            -lateral_clearance,
                            lateral_clearance,
                        ),
                    ],
                    dtype=np.float64,
                )
            else:
                # The puck is too close to the wall for a mallet-sized pass.
                # Move inward first and then push along the wall.
                self.waypoint = np.asarray(
                    [ctx.puck[0], inward * lateral_clearance], dtype=np.float64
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
                [ctx.puck[0], inward * lateral_clearance], dtype=np.float64
            )
        elif self.phase is CornerClearPhase.EXIT:
            target = np.asarray(
                [ctx.puck[0] + 0.18, ctx.puck[1] * 0.5], dtype=np.float64
            )
        else:
            target = self.waypoint
        return StateOutput(target)


class StrikeState:
    def __init__(self, config: ModularConfig) -> None:
        self.config = config
        self.phase = StrikePhase.APPROACH
        self.target: np.ndarray | None = None
        self.hit_started_at: float | None = None

    def latch(self, ctx: OpponentContext) -> None:
        goal = np.asarray([ctx.field_length / 2.0, 0.0], dtype=np.float64)
        direction = goal - ctx.puck
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-6:
            direction = np.asarray([1.0, 0.0])
            norm = 1.0
        direction /= norm
        self.target = ctx.puck - direction * self.config.strike_standoff_m

    def output(self, ctx: OpponentContext, config: ModularConfig) -> StateOutput:
        if self.target is None:
            self.latch(ctx)
        assert self.target is not None
        if self.phase is StrikePhase.APPROACH:
            if np.linalg.norm(ctx.mallet - self.target) <= config.target_tolerance_m:
                self.phase = StrikePhase.HIT
                self.hit_started_at = ctx.now
            return StateOutput(self.target)
        if self.phase is StrikePhase.FINISHED:
            return StateOutput(ctx.mallet, speed_cap=0.0)

        goal = np.asarray([ctx.field_length / 2.0, 0.0], dtype=np.float64)
        direction = goal - ctx.puck
        direction /= max(float(np.linalg.norm(direction)), 1e-6)
        target = ctx.puck + direction * 0.30
        free_space = self._ray_distance_to_bounds(ctx, direction, config)
        hit_cap = float(np.sqrt(max(0.0, 2.0 * config.accel_planning * free_space)))
        if (
            self.hit_started_at is not None
            and ctx.now - self.hit_started_at >= config.strike_hit_duration_s
        ) or float(ctx.puck_velocity[0]) >= config.strike_hit_detection_speed_mps:
            self.phase = StrikePhase.FINISHED
            return StateOutput(ctx.mallet, speed_cap=0.0)
        return StateOutput(target, speed_cap=hit_cap)

    @staticmethod
    def _ray_distance_to_bounds(
        ctx: OpponentContext, direction: np.ndarray, config: ModularConfig
    ) -> float:
        limits = np.asarray(
            [
                ctx.field_length / 2.0 - config.python_edge_margin_m,
                ctx.field_width / 2.0 - config.python_edge_margin_m,
            ]
        )
        distances = []
        for coordinate, component, limit in zip(ctx.mallet, direction, limits):
            if component > 1e-9:
                distances.append((limit - coordinate) / component)
            elif component < -1e-9:
                distances.append((-limit - coordinate) / component)
        return max(0.0, min(distances, default=0.0))

