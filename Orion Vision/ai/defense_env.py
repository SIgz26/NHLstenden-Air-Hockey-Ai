"""Staged SAC environments for positioning the mallet in front of the puck."""

from __future__ import annotations

import numpy as np

from ai.air_hockey_env import AirHockeyGymEnv
from core.coordinate_contract import ROBOT_LENGTH_BOUNDS_M, ROBOT_WIDTH_BOUNDS_M


class PuckDefenseEnv(AirHockeyGymEnv):
    """Align on a stationary puck, then intercept a puck moving toward our goal.

    Internal positions are ``[length, width]``. Positive length points toward
    our goal, so the mallet's defensive target is just goal-side of the puck.
    """

    DEFENSE_GAP_M = 0.14

    def __init__(self, max_episode_steps: int = 800, seed: int | None = None):
        super().__init__(max_episode_steps=max_episode_steps, seed=seed, opponent_type="none")
        self._previous_target_distance = 0.0
        self._previous_goalward_speed = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = super().reset(seed=seed, options=options)
        half_length = self.FIELD_LENGTH_M / 2.0
        puck_length = float(self._rng.uniform(-0.45, 0.15))
        puck_width = float(self._rng.uniform(-0.34, 0.34))
        self._puck_position[:] = (puck_length, puck_width)
        self._robot_position[:] = (
            float(np.clip(-0.55 + self._rng.uniform(-0.02, 0.02), *ROBOT_LENGTH_BOUNDS_M)),
            float(self._rng.uniform(-0.32, 0.32)),
        )
        self._robot_velocity[:] = 0.0
        self._opponent_position[:] = (half_length * 0.72, 0.0)
        self._opponent_velocity[:] = 0.0
        self._set_initial_puck_velocity()
        self._previous_target_distance = self._target_distance()
        self._previous_goalward_speed = max(0.0, float(self._puck_velocity[0]))
        self._episode_return = 0.0
        self._steps = 0
        self._observation = self._make_observation()
        return self._observation.copy(), info

    def _set_initial_puck_velocity(self) -> None:
        self._puck_velocity[:] = 0.0

    def _target_position(self) -> np.ndarray:
        target_length = min(
            float(self._puck_position[0]) + self.DEFENSE_GAP_M,
            ROBOT_LENGTH_BOUNDS_M[1],
        )
        return np.asarray(
            (np.clip(target_length, *ROBOT_LENGTH_BOUNDS_M),
             np.clip(self._puck_position[1], *ROBOT_WIDTH_BOUNDS_M)),
            dtype=np.float64,
        )

    def _target_distance(self) -> float:
        return float(np.linalg.norm(self._robot_position - self._target_position()))

    def step(self, action: np.ndarray):
        old_return = self._episode_return
        old_target_distance = self._previous_target_distance
        old_goalward_speed = max(0.0, float(self._puck_velocity[0]))
        observation, _base_reward, terminated, truncated, info = super().step(action)

        distance = self._target_distance()
        progress = old_target_distance - distance
        speed_toward_goal = max(0.0, float(self._puck_velocity[0]))
        speed_reduction = max(0.0, old_goalward_speed - speed_toward_goal)
        components = {
            "defensive_position": -2.0 * distance,
            "position_progress": 1.0 * progress,
            "block_contact": 3.0 if info.get("robot_contact") and old_goalward_speed > 0.05 else 0.0,
            "slow_or_redirect_puck": 2.0 * speed_reduction,
            "goal_scored": -8.0 if info.get("goal_scored") else 0.0,
            "effort": -0.02 * float(np.square(np.asarray(action, dtype=np.float32)).sum()),
        }
        reward = float(sum(components.values()))
        # The base environment records its own task reward; replace that episode
        # total with the defense reward returned here.
        self._episode_return = old_return + reward
        self._previous_target_distance = distance
        self._previous_goalward_speed = speed_toward_goal
        info["episode_return"] = self._episode_return
        info["defense_target_distance_m"] = distance
        info["puck_goalward_speed_mps"] = speed_toward_goal
        info["reward_components"] = components
        return observation, reward, terminated, truncated, info


class StaticPuckDefenseEnv(PuckDefenseEnv):
    """Stage 1: align with a puck while it and the opponent remain still."""

    def _set_initial_puck_velocity(self) -> None:
        self._puck_velocity[:] = 0.0


class MovingPuckDefenseEnv(PuckDefenseEnv):
    """Stage 2: block a physical puck moving toward the defended goal."""

    def _set_initial_puck_velocity(self) -> None:
        # Positive length points toward our goal. Small lateral variation makes
        # interception require both positioning and tracking.
        self._puck_velocity[:] = (
            self._rng.uniform(0.55, 1.25),
            self._rng.uniform(-0.35, 0.35),
        )
