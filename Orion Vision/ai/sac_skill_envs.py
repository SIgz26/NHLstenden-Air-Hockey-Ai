"""Four progressive 12D SAC environments for physical transfer experiments."""

from __future__ import annotations

import numpy as np

from ai.air_hockey_env import AirHockeyGymEnv
from ai.puck_x_alignment_env import PuckXAlignmentEnv
from core.coordinate_contract import (
    ROBOT_LENGTH_BOUNDS_M,
    ROBOT_WIDTH_BOUNDS_M,
    apply_nuc_edge_guard,
    staged_sac_500_action_to_velocity_mps,
)


class ApproachPuckEnv(AirHockeyGymEnv):
    """Approach a stationary puck and stop at a safe distance without contact."""

    APPROACH_GAP_M = 0.14
    ROBOT_START_LENGTH_M = -0.76

    def __init__(self, max_episode_steps: int = 1000, seed: int | None = None):
        super().__init__(max_episode_steps=max_episode_steps, seed=seed, opponent_type="none")
        self._approach_target = np.zeros(2, dtype=np.float64)
        self._previous_approach_distance = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        puck_length = self._rng.uniform(-0.50, -0.20)
        puck_width = self._rng.uniform(-0.28, 0.28)
        self._puck_position[:] = (puck_length, puck_width)
        self._puck_velocity[:] = 0.0
        self._robot_position[:] = (
            np.clip(self.ROBOT_START_LENGTH_M, *ROBOT_LENGTH_BOUNDS_M),
            self._rng.uniform(-0.36, 0.36),
        )
        self._robot_velocity[:] = 0.0
        self._approach_target[:] = (
            np.clip(puck_length - self.APPROACH_GAP_M, *ROBOT_LENGTH_BOUNDS_M),
            np.clip(puck_width, *ROBOT_WIDTH_BOUNDS_M),
        )
        self._previous_approach_distance = float(
            np.linalg.norm(self._robot_position - self._approach_target)
        )
        self._steps = 0
        self._episode_return = 0.0
        self._observation = self._make_observation()
        return self._observation.copy(), {}

    def step(self, action: np.ndarray):
        action = _validated_action(action)
        _advance_robot(self, action)
        distance = float(np.linalg.norm(self._robot_position - self._approach_target))
        progress = self._previous_approach_distance - distance
        self._previous_approach_distance = distance
        speed = float(np.linalg.norm(self._robot_velocity))
        reward_components = {
            "approach_distance": -2.0 * distance,
            "approach_progress": 4.0 * progress,
            "settle_at_target": -0.25 * speed,
            "effort": -0.01 * float(np.sum(np.square(action))),
        }
        reached = distance <= 0.025 and speed <= 0.04
        if reached:
            reward_components["safe_stop_bonus"] = 1.0
        reward = float(sum(reward_components.values()))
        self._steps += 1
        self._episode_return += reward
        self._observation = self._make_observation()
        truncated = self._steps >= self.max_episode_steps
        info = {
            "episode_return": self._episode_return,
            "approach_distance_m": distance,
            "safe_stop": reached,
            "robot_speed_mps": speed,
            "reward_components": reward_components,
        }
        return self._observation.copy(), reward, reached, truncated, info


class ContactTaskEnv(AirHockeyGymEnv):
    """Shared puck collision dynamics for the contact and aimed-hit stages."""

    def __init__(self, max_episode_steps: int = 1000, seed: int | None = None):
        super().__init__(max_episode_steps=max_episode_steps, seed=seed, opponent_type="none")

    def _apply_hockey_step(self, action: np.ndarray):
        action = _validated_action(action)
        _advance_robot(self, action)
        self._puck_position += self._puck_velocity * self.DT
        self._resolve_puck_walls()
        self._puck_velocity *= 1.0 - self.PUCK_AIR_FRICTION * self.DT
        puck_velocity_before_hit = self._puck_velocity.copy()
        relative_speed = float(np.linalg.norm(self._robot_velocity - self._puck_velocity))
        robot_contact = self._resolve_mallet_puck_collision(
            self._robot_position, self._robot_velocity
        )
        puck_delta_velocity = self._puck_velocity - puck_velocity_before_hit
        self._resolve_puck_walls()
        self._steps += 1
        self._observation = self._make_observation()
        truncated = self._steps >= self.max_episode_steps
        return action, robot_contact, relative_speed, puck_delta_velocity, truncated


class GentleContactEnv(ContactTaskEnv):
    """Reach and gently touch a stationary puck in the robot's half."""

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        puck_length = self._rng.uniform(-0.48, -0.24)
        puck_width = self._rng.uniform(-0.28, 0.28)
        self._puck_position[:] = (puck_length, puck_width)
        self._puck_velocity[:] = 0.0
        self._robot_position[:] = (
            np.clip(puck_length - 0.19, *ROBOT_LENGTH_BOUNDS_M),
            np.clip(puck_width + self._rng.uniform(-0.07, 0.07), *ROBOT_WIDTH_BOUNDS_M),
        )
        self._robot_velocity[:] = 0.0
        self._previous_robot_puck_distance = float(
            np.linalg.norm(self._puck_position - self._robot_position)
        )
        self._steps = 0
        self._episode_return = 0.0
        self._observation = self._make_observation()
        return self._observation.copy(), {}

    def step(self, action: np.ndarray):
        distance_before = float(np.linalg.norm(self._puck_position - self._robot_position))
        action, contact, relative_speed, _delta, truncated = self._apply_hockey_step(action)
        distance_after = float(np.linalg.norm(self._puck_position - self._robot_position))
        reward_components = {
            "approach_distance": -1.5 * distance_after,
            "approach_progress": 2.0 * (distance_before - distance_after),
            "effort": -0.01 * float(np.sum(np.square(action))),
        }
        if contact:
            reward_components["gentle_contact"] = 1.0 / (1.0 + relative_speed)
        reward = float(sum(reward_components.values()))
        self._episode_return += reward
        info = {
            "episode_return": self._episode_return,
            "robot_contact": contact,
            "relative_contact_speed_mps": relative_speed if contact else 0.0,
            "puck_position_m": self._puck_position.copy(),
            "reward_components": reward_components,
        }
        return self._observation.copy(), reward, contact, truncated, info


class DirectedHitEnv(ContactTaskEnv):
    """Contact the puck and impart velocity toward the center of the far goal."""

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        puck_length = self._rng.uniform(-0.42, -0.22)
        puck_width = self._rng.uniform(-0.18, 0.18)
        self._puck_position[:] = (puck_length, puck_width)
        self._puck_velocity[:] = 0.0
        self._robot_position[:] = (
            np.clip(puck_length - 0.18, *ROBOT_LENGTH_BOUNDS_M),
            np.clip(puck_width + self._rng.uniform(-0.07, 0.07), *ROBOT_WIDTH_BOUNDS_M),
        )
        self._robot_velocity[:] = 0.0
        self._steps = 0
        self._episode_return = 0.0
        self._observation = self._make_observation()
        return self._observation.copy(), {}

    def step(self, action: np.ndarray):
        distance_before = float(np.linalg.norm(self._puck_position - self._robot_position))
        action, contact, _relative_speed, delta_velocity, truncated = self._apply_hockey_step(action)
        distance_after = float(np.linalg.norm(self._puck_position - self._robot_position))
        reward_components = {
            "approach_distance": -0.8 * distance_after,
            "approach_progress": 1.5 * (distance_before - distance_after),
            "effort": -0.01 * float(np.sum(np.square(action))),
        }
        if contact:
            to_goal = np.asarray(
                (self.FIELD_LENGTH_M / 2.0, 0.0), dtype=np.float64
            ) - self._puck_position
            goal_direction = to_goal / max(float(np.linalg.norm(to_goal)), 1e-9)
            useful_impulse = float(np.dot(delta_velocity, goal_direction))
            reward_components["aimed_hit"] = float(
                np.clip(useful_impulse, -1.0, 2.0)
            )
            reward_components["contact"] = 0.5
        reward = float(sum(reward_components.values()))
        self._episode_return += reward
        info = {
            "episode_return": self._episode_return,
            "robot_contact": contact,
            "puck_velocity_change_mps": delta_velocity.copy(),
            "reward_components": reward_components,
        }
        return self._observation.copy(), reward, contact, truncated, info


def _validated_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError("Staged SAC action must contain two finite values")
    return np.clip(action, -1.0, 1.0)


def _advance_robot(env: AirHockeyGymEnv, action: np.ndarray) -> None:
    target_velocity = staged_sac_500_action_to_velocity_mps(action)
    target_velocity = apply_nuc_edge_guard(
        env._robot_position,
        env._robot_velocity,
        target_velocity,
    )
    env._advance_mallet(
        env._robot_position,
        env._robot_velocity,
        target_velocity,
        ROBOT_LENGTH_BOUNDS_M,
        ROBOT_WIDTH_BOUNDS_M,
    )
