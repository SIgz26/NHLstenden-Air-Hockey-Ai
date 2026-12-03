"""SAC task for learning a clockwise rounded-square mallet route."""

from __future__ import annotations

import numpy as np

from ai.air_hockey_env import AirHockeyGymEnv
from core.coordinate_contract import (
    ROBOT_LENGTH_BOUNDS_M,
    ROBOT_WIDTH_BOUNDS_M,
    apply_nuc_edge_guard,
    xy_action_to_velocity_mps,
)


class SquareRouteEnv(AirHockeyGymEnv):
    """Train a 12D physical-X/Y policy to move the robot clockwise in a loop.

    Puck and opponent observations are randomized nuisance inputs. The route
    direction is recoverable from robot position and velocity, so the policy
    can be loaded by the regular live controller without a route-phase adapter.
    """

    ROUTE_CENTER_LENGTH_M = -0.55
    ROUTE_HALF_SIZE_M = 0.18
    ROUTE_SAMPLES = 512
    TARGET_ROUTE_SPEED_MPS = 0.35

    def __init__(self, max_episode_steps: int = 1000, seed: int | None = None):
        super().__init__(
            max_episode_steps=max_episode_steps,
            seed=seed,
            reward_mode="balanced",
            opponent_type="none",
        )
        theta = np.linspace(0.0, 2.0 * np.pi, self.ROUTE_SAMPLES, endpoint=False)
        # A rounded square has smooth corners and a stable clockwise tangent.
        exponent = 0.5  # superellipse exponent: x/y = sign(cos/sin) * sqrt(abs(...))
        length_offset = np.sign(np.cos(theta)) * np.abs(np.cos(theta)) ** exponent
        width_offset = np.sign(np.sin(theta)) * np.abs(np.sin(theta)) ** exponent
        self._route = np.column_stack(
            (
                self.ROUTE_CENTER_LENGTH_M + self.ROUTE_HALF_SIZE_M * length_offset,
                self.ROUTE_HALF_SIZE_M * width_offset,
            )
        ).astype(np.float64)
        self._route_segments = np.roll(self._route, -1, axis=0) - self._route
        self._route_segment_lengths = np.linalg.norm(self._route_segments, axis=1)
        self._previous_route_error = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        route_index = int(self._rng.integers(0, self.ROUTE_SAMPLES))
        self._robot_position[:] = self._route[route_index] + self._rng.uniform(-0.025, 0.025, 2)
        self._robot_position[0] = np.clip(
            self._robot_position[0], *ROBOT_LENGTH_BOUNDS_M
        )
        self._robot_position[1] = np.clip(
            self._robot_position[1], *ROBOT_WIDTH_BOUNDS_M
        )
        self._robot_velocity[:] = 0.0

        # Randomize unrelated live-observation fields so the policy cannot
        # solve the route by memorizing fixed puck/opponent values.
        self._puck_position[:] = (
            self._rng.uniform(-self.FIELD_LENGTH_M / 2.0, self.FIELD_LENGTH_M / 2.0),
            self._rng.uniform(-self.FIELD_WIDTH_M / 2.0, self.FIELD_WIDTH_M / 2.0),
        )
        self._puck_velocity[:] = self._rng.uniform(-0.8, 0.8, 2)
        self._opponent_position[:] = (
            self._rng.uniform(0.15, self.FIELD_LENGTH_M / 2.0),
            self._rng.uniform(-self.FIELD_WIDTH_M / 2.0, self.FIELD_WIDTH_M / 2.0),
        )
        self._opponent_velocity[:] = 0.0
        self._previous_route_error = self._route_projection(self._robot_position)[0]
        self._episode_return = 0.0
        self._steps = 0
        self._observation = self._make_observation()
        return self._observation.copy(), {}

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Square-route action must contain two finite values")
        action = np.clip(action, -1.0, 1.0)
        target_velocity = xy_action_to_velocity_mps(action)
        target_velocity = apply_nuc_edge_guard(
            self._robot_position,
            self._robot_velocity,
            target_velocity,
        )
        self._advance_mallet(
            self._robot_position,
            self._robot_velocity,
            target_velocity,
            ROBOT_LENGTH_BOUNDS_M,
            ROBOT_WIDTH_BOUNDS_M,
        )

        route_error, _route_point, tangent = self._route_projection(self._robot_position)
        tangent_speed = float(np.dot(self._robot_velocity, tangent))
        normal_speed = float(np.linalg.norm(self._robot_velocity - tangent_speed * tangent))
        error_progress = self._previous_route_error - route_error
        self._previous_route_error = route_error

        target_speed = self.TARGET_ROUTE_SPEED_MPS
        speed_error = tangent_speed - target_speed
        reward_components = {
            "clockwise_progress": 0.25 * tangent_speed,
            "route_speed": -4.0 * speed_error * speed_error,
            "route_error": -3.0 * route_error,
            "route_approach": 2.0 * error_progress,
            "sideways_motion": -0.15 * normal_speed,
            "effort": -0.003 * float(np.sum(np.square(action))),
        }
        reward = float(sum(reward_components.values()))

        self._steps += 1
        self._episode_return += reward
        self._observation = self._make_observation()
        truncated = self._steps >= self.max_episode_steps
        info = {
            "episode_return": self._episode_return,
            "route_error_m": route_error,
            "clockwise_speed_mps": tangent_speed,
            "reward_components": reward_components,
        }
        return self._observation.copy(), reward, False, truncated, info

    def _route_projection(self, position: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        offsets = position - self._route
        segment_lengths_sq = np.square(self._route_segment_lengths)
        fractions = np.clip(
            np.einsum("ij,ij->i", offsets, self._route_segments) / segment_lengths_sq,
            0.0,
            1.0,
        )
        projections = self._route + fractions[:, None] * self._route_segments
        distances = np.linalg.norm(position - projections, axis=1)
        index = int(np.argmin(distances))
        tangent = self._route_segments[index] / self._route_segment_lengths[index]
        return float(distances[index]), projections[index], tangent
