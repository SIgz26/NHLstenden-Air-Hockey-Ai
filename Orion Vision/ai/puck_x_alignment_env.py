"""SAC task that aligns the mallet laterally with the puck."""

from __future__ import annotations

import numpy as np

from ai.air_hockey_env import AirHockeyGymEnv
from core.coordinate_contract import (
    ROBOT_LENGTH_BOUNDS_M,
    ROBOT_WIDTH_BOUNDS_M,
    apply_nuc_edge_guard,
    MALLET_MAX_ACCELERATION_MPS2,
    CONTROL_DT_S,
    puck_x_alignment_500_action_to_velocity_mps,
)


class PuckXAlignmentEnv(AirHockeyGymEnv):
    """Move only on physical X to match the puck's X, holding physical Y.

    Internal physics vectors are ``[length, width]``. Therefore policy action
    index 0 controls physical X/width, and action index 1 controls physical
    Y/length. The 12D observation is the same one used for live SAC inference.
    """

    ROBOT_Y_ANCHOR_M = -0.55
    ALIGNMENT_DEADBAND_M = 0.01

    def __init__(self, max_episode_steps: int = 1000, seed: int | None = None):
        super().__init__(
            max_episode_steps=max_episode_steps,
            seed=seed,
            reward_mode="balanced",
            opponent_type="none",
        )
        self._previous_alignment_error = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        self._robot_position[:] = (
            np.clip(
                self.ROBOT_Y_ANCHOR_M + self._rng.uniform(-0.02, 0.02),
                *ROBOT_LENGTH_BOUNDS_M,
            ),
            self._rng.uniform(-0.36, 0.36),
        )
        self._robot_velocity[:] = 0.0

        # Randomize the live-observation fields unrelated to lateral alignment.
        self._puck_position[:] = (
            self._rng.uniform(-self.FIELD_LENGTH_M / 2.0, self.FIELD_LENGTH_M / 2.0),
            self._rng.uniform(-0.36, 0.36),
        )
        self._puck_velocity[:] = self._rng.uniform(-0.8, 0.8, 2)
        self._opponent_position[:] = (
            self._rng.uniform(0.15, self.FIELD_LENGTH_M / 2.0),
            self._rng.uniform(-self.FIELD_WIDTH_M / 2.0, self.FIELD_WIDTH_M / 2.0),
        )
        self._opponent_velocity[:] = 0.0
        self._previous_alignment_error = self._alignment_error()
        self._episode_return = 0.0
        self._steps = 0
        self._observation = self._make_observation()
        return self._observation.copy(), {}

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Puck-alignment action must contain two finite values")
        action = np.clip(action, -1.0, 1.0)
        target_velocity = puck_x_alignment_500_action_to_velocity_mps(action)
        target_velocity = apply_nuc_edge_guard(
            self._robot_position,
            self._robot_velocity,
            target_velocity,
        )
        previous_velocity = self._robot_velocity.copy()
        self._advance_mallet(
            self._robot_position,
            self._robot_velocity,
            target_velocity,
            ROBOT_LENGTH_BOUNDS_M,
            ROBOT_WIDTH_BOUNDS_M,
        )

        alignment_error = self._alignment_error()
        effective_error = max(0.0, alignment_error - self.ALIGNMENT_DEADBAND_M)
        previous_effective_error = max(
            0.0, self._previous_alignment_error - self.ALIGNMENT_DEADBAND_M
        )
        error_progress = previous_effective_error - effective_error
        self._previous_alignment_error = alignment_error
        lateral_speed = float(self._robot_velocity[1])
        normalized_acceleration = float(
            np.linalg.norm(self._robot_velocity - previous_velocity)
            / max(MALLET_MAX_ACCELERATION_MPS2 * CONTROL_DT_S, 1e-9)
        )
        settle_weight = 0.8 if alignment_error <= 0.03 else 0.2

        # Physical Y velocity is locked to zero by puck_x_alignment_500_action_to_velocity_mps,
        # so only action[1] needs regularization; omitting uncontrollable Y position noise
        # keeps episode returns comparable across resets.
        reward_components = {
            "x_alignment": -4.0 * effective_error,
            "alignment_progress": 1.5 * error_progress,
            "settle_on_target": -settle_weight * abs(lateral_speed),
            "avoid_y_action": -0.3 * float(action[1] ** 2),
            "action_effort": -0.08 * float(action[0] ** 2),
            "acceleration_smoothness": -0.015 * normalized_acceleration**2,
        }
        reward = float(sum(reward_components.values()))

        self._steps += 1
        self._episode_return += reward
        self._observation = self._make_observation()
        truncated = self._steps >= self.max_episode_steps
        info = {
            "episode_return": self._episode_return,
            "puck_x_m": float(self._puck_position[1]),
            "robot_x_m": float(self._robot_position[1]),
            "robot_y_m": float(self._robot_position[0]),
            "x_alignment_error_m": alignment_error,
            "effective_alignment_error_m": effective_error,
            "robot_x_speed_mps": lateral_speed,
            "reward_components": reward_components,
        }
        return self._observation.copy(), reward, False, truncated, info

    def _alignment_error(self) -> float:
        target_x = float(
            np.clip(self._puck_position[1], *ROBOT_WIDTH_BOUNDS_M)
        )
        return abs(float(self._robot_position[1]) - target_x)


class MovingPuckXAlignmentEnv(PuckXAlignmentEnv):
    """Track the lateral position of a puck that moves and rebounds on the table."""

    def step(self, action: np.ndarray):
        # Move the puck before evaluating alignment so the policy must track its
        # current position rather than memorize the reset position.
        self._puck_position += self._puck_velocity * self.DT
        self._puck_velocity *= 1.0 - self.PUCK_AIR_FRICTION * self.DT
        self._resolve_puck_walls()
        return super().step(action)
