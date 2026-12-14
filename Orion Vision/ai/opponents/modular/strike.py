"""Strike behavior: latch one attack line and execute one bounded hit."""

from __future__ import annotations

import numpy as np

from .config import ModularConfig
from .states import OpponentContext, StateOutput, StrikePhase


class StrikeState:
    def __init__(self, config: ModularConfig) -> None:
        self.config = config
        self.phase = StrikePhase.APPROACH
        self.target: np.ndarray | None = None
        self.attack_direction: np.ndarray | None = None
        self.hit_started_at: float | None = None

    def latch(self, ctx: OpponentContext) -> None:
        goal = np.asarray([ctx.field_length / 2.0, 0.0], dtype=np.float64)
        direction = goal - ctx.predicted_puck
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-6:
            direction = np.asarray([1.0, 0.0])
            norm = 1.0
        direction /= norm
        self.attack_direction = direction.copy()
        self.target = (
            ctx.predicted_puck - direction * self.config.strike_standoff_m
        )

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

        assert self.attack_direction is not None
        direction = self.attack_direction
        impact_point = self.target + direction * config.strike_standoff_m
        target = impact_point + direction * 0.30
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

