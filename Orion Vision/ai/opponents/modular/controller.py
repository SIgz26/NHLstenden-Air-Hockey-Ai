"""Finite-state coordinator implementing the existing BaseOpponent contract."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from ai.opponents.base_opponent import BaseOpponent

from .config import ModularConfig
from .corner_clear import CornerClearState
from .defend import DefendState
from .receive import ReceiveState
from .states import ModularState, OpponentContext, StrikePhase
from .strike import StrikeState
from .velocity_controller import PositionVelocityController


class ModularOpponent(BaseOpponent):
    """Defend, receive, clear corners, and perform one-shot strikes."""

    def __init__(
        self,
        config: ModularConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        forced_state: ModularState | None = None,
    ) -> None:
        self.config = config or ModularConfig()
        self._clock = clock
        self.forced_state = forced_state
        self.velocity_controller = PositionVelocityController(self.config)
        self.state = ModularState.DEFEND
        self.corner_phase = None
        self.corner_clear_waypoint: np.ndarray | None = None
        self.strike_phase = None
        self.strike_target: np.ndarray | None = None
        self._state_entered_at = float("-inf")
        self._corner_state = CornerClearState()
        self._strike_state = StrikeState(self.config)

    def safe_stop(self) -> tuple[float, float]:
        self.velocity_controller.reset()
        return 0.0, 0.0

    def get_action(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        opponent_pos: np.ndarray,
        field_length: float,
        field_width: float,
        mallet_radius: float,
        *,
        now: float | None = None,
    ) -> np.ndarray:
        now = self._clock() if now is None else float(now)
        puck_global = np.asarray(puck_pos, dtype=np.float64).reshape(2)
        velocity_global = np.asarray(puck_vel, dtype=np.float64).reshape(2)
        mallet_global = np.asarray(opponent_pos, dtype=np.float64).reshape(2)
        # Local forward is always positive toward the opponent. This keeps the
        # state logic identical for the left and right player in the simulator.
        side_sign = 1.0 if mallet_global[0] <= 0.0 else -1.0
        puck = puck_global.copy()
        puck[0] *= side_sign
        velocity = velocity_global.copy()
        velocity[0] *= side_sign
        mallet = mallet_global.copy()
        mallet[0] *= side_sign
        prediction_time = float(
            np.clip(
                self.config.puck_prediction_time_s,
                0.0,
                self.config.max_prediction_time_s,
            )
        )
        predicted_puck = puck + velocity * prediction_time
        predicted_puck = np.asarray(
            [
                np.clip(
                    predicted_puck[0],
                    -float(field_length) / 2.0,
                    float(field_length) / 2.0,
                ),
                np.clip(
                    predicted_puck[1],
                    -float(field_width) / 2.0,
                    float(field_width) / 2.0,
                ),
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
            now=now,
        )

        self._select_state(ctx, now)
        output = self._state_output(ctx)
        if self.state is ModularState.STRIKE:
            self.strike_phase = self._strike_state.phase
            self.strike_target = None if self._strike_state.target is None else self._strike_state.target.copy()
            if self._strike_state.phase is StrikePhase.FINISHED:
                self.state = ModularState.DEFEND
                self._state_entered_at = now
                self.velocity_controller.reset()
                return np.zeros(2, dtype=np.float64)
        if self.state is ModularState.CORNER_CLEAR:
            self.corner_phase = self._corner_state.phase
            self.corner_clear_waypoint = None if self._corner_state.waypoint is None else self._corner_state.waypoint.copy()

        local_velocity = self.velocity_controller.compute(
            output.target,
            ctx.mallet,
            max(0.01, now - getattr(self, "_last_time", now)),
            output.speed_cap,
        )
        self._last_time = now
        global_velocity = local_velocity.copy()
        global_velocity[0] *= side_sign
        return global_velocity

    def _select_state(self, ctx: OpponentContext, now: float) -> None:
        if self.state is ModularState.STRIKE:
            return
        desired = self.forced_state or ModularState.DEFEND
        if self.forced_state is None and self._corner_condition(ctx):
            desired = ModularState.CORNER_CLEAR
        elif self.forced_state is None and self._receive_condition(ctx):
            desired = ModularState.RECEIVE
        elif self.forced_state is None and self._strike_condition(ctx):
            desired = ModularState.STRIKE
        elapsed = now - self._state_entered_at
        if desired != self.state and (self._state_entered_at == float("-inf") or elapsed >= self.config.state_min_dwell_s):
            self._enter_state(desired, ctx, now)

    def _enter_state(self, state: ModularState, ctx: OpponentContext, now: float) -> None:
        self.state = state
        self._state_entered_at = now
        self.velocity_controller.reset()
        if state is ModularState.CORNER_CLEAR:
            self._corner_state = CornerClearState()
        elif state is ModularState.STRIKE:
            self._strike_state = StrikeState(self.config)
            self._strike_state.latch(ctx)

    def _state_output(self, ctx: OpponentContext):
        if self.state is ModularState.RECEIVE:
            return ReceiveState().output(ctx, self.config)
        if self.state is ModularState.CORNER_CLEAR:
            return self._corner_state.output(ctx, self.config)
        if self.state is ModularState.STRIKE:
            return self._strike_state.output(ctx, self.config)
        return DefendState().output(ctx, self.config)

    def _corner_condition(self, ctx: OpponentContext) -> bool:
        half_length = ctx.field_length / 2.0
        half_width = ctx.field_width / 2.0
        return (
            ctx.predicted_puck[0] <= -half_length + self.config.corner_margin_m
            and abs(ctx.predicted_puck[1]) >= half_width - self.config.corner_margin_m
            and float(np.linalg.norm(ctx.puck_velocity)) <= self.config.slow_puck_speed_mps
        )

    def _receive_condition(self, ctx: OpponentContext) -> bool:
        return (
            ctx.puck_velocity[0] < -self.config.high_puck_speed_mps
            and ctx.predicted_puck[0] > ctx.mallet[0] - 0.20
        )

    def _strike_condition(self, ctx: OpponentContext) -> bool:
        return (
            ctx.predicted_puck[0] > -ctx.field_length / 2.0 + self.config.corner_margin_m
            and ctx.predicted_puck[0] < ctx.field_length / 2.0 - self.config.python_edge_margin_m
            and float(np.linalg.norm(ctx.puck_velocity)) <= self.config.max_speed
            and float(np.linalg.norm(ctx.puck_velocity)) >= self.config.strike_min_speed_mps
        )

