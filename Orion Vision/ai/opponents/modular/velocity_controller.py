"""Position-to-velocity conversion for the modular opponent."""

from __future__ import annotations

import numpy as np

from .config import ModularConfig


class PositionVelocityController:
    """Filtered PD controller with acceleration and speed limits."""

    def __init__(self, config: ModularConfig) -> None:
        self.config = config
        self._previous_position: np.ndarray | None = None
        self._velocity = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self._previous_position = None
        self._velocity[:] = 0.0

    def compute(
        self,
        target: np.ndarray,
        position: np.ndarray,
        dt_s: float,
        speed_cap: float | None = None,
    ) -> np.ndarray:
        dt = max(float(dt_s), 1e-4)
        target = np.asarray(target, dtype=np.float64).reshape(2)
        position = np.asarray(position, dtype=np.float64).reshape(2)
        if self._previous_position is None:
            measured_velocity = np.zeros(2, dtype=np.float64)
        else:
            measured_velocity = (position - self._previous_position) / dt
        self._previous_position = position.copy()

        requested = self.config.kp * (target - position) - self.config.kd * measured_velocity
        limit = self.config.max_speed if speed_cap is None else min(self.config.max_speed, speed_cap)
        requested_norm = float(np.linalg.norm(requested))
        if requested_norm > limit > 0.0:
            requested *= limit / requested_norm

        max_delta = self.config.accel_planning * dt
        delta = np.clip(requested - self._velocity, -max_delta, max_delta)
        self._velocity += delta
        velocity_norm = float(np.linalg.norm(self._velocity))
        if velocity_norm > limit > 0.0:
            self._velocity *= limit / velocity_norm
        return self._velocity.copy()

