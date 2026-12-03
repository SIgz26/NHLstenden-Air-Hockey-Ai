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
    """Navigate behind a stationary puck and stop at a safe distance."""

    APPROACH_GAP_M = 0.14
    APPROACH_CLEARANCE_M = 0.10
    ROBOT_START_LENGTH_M = -0.76

    def __init__(self, max_episode_steps: int = 1000, seed: int | None = None):
        super().__init__(max_episode_steps=max_episode_steps, seed=seed, opponent_type="none")
        self._approach_target = np.zeros(2, dtype=np.float64)
        self._previous_approach_distance = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        self._start_scenario = str(
            self._rng.choice(("behind", "side", "ahead"), p=(0.25, 0.25, 0.50))
        )
        # In ahead-start episodes, keep the puck deep enough in our half that
        # the robot can begin safely in front of it within its legal bounds.
        puck_length = (
            self._rng.uniform(-0.60, -0.46)
            if self._start_scenario == "ahead"
            else self._rng.uniform(-0.50, -0.20)
        )
        # Leave room on either side so starts in front of the puck have a
        # reachable, collision-free route around it.
        puck_width = self._rng.uniform(-0.20, 0.20)
        self._puck_position[:] = (puck_length, puck_width)
        self._puck_velocity[:] = 0.0
        robot_length_min = ROBOT_LENGTH_BOUNDS_M[0]
        robot_length_max = min(ROBOT_LENGTH_BOUNDS_M[1], -0.02)
        for _ in range(32):
            if self._start_scenario == "behind":
                candidate = np.asarray(
                    (
                        self._rng.uniform(robot_length_min, puck_length - 0.22),
                        self._rng.uniform(-0.34, 0.34),
                    ),
                    dtype=np.float64,
                )
            elif self._start_scenario == "side":
                side = -1.0 if self._rng.random() < 0.5 else 1.0
                candidate = np.asarray(
                    (
                        puck_length + self._rng.uniform(-0.05, 0.05),
                        puck_width + side * self._rng.uniform(0.16, 0.24),
                    ),
                    dtype=np.float64,
                )
            else:
                candidate = np.asarray(
                    (
                        min(
                            puck_length + self._rng.uniform(0.18, 0.34),
                            robot_length_max,
                        ),
                        puck_width + self._rng.uniform(-0.06, 0.06),
                    ),
                    dtype=np.float64,
                )
            candidate[0] = np.clip(candidate[0], robot_length_min, robot_length_max)
            candidate[1] = np.clip(candidate[1], *ROBOT_WIDTH_BOUNDS_M)
            if np.linalg.norm(candidate - self._puck_position) > (
                self.MALLET_PUCK_COLLISION_DISTANCE_M + 0.06
            ):
                self._robot_position[:] = candidate
                break
        else:
            self._start_scenario = "behind"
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
        puck_distance = float(np.linalg.norm(self._puck_position - self._robot_position))
        puck_contact = puck_distance <= self.MALLET_PUCK_COLLISION_DISTANCE_M
        safe_distance = self.MALLET_PUCK_COLLISION_DISTANCE_M + self.APPROACH_CLEARANCE_M
        clearance_deficit = max(0.0, safe_distance - puck_distance) / safe_distance
        reached = (not puck_contact) and distance <= 0.025 and speed <= 0.04
        waiting_on_opponent_side = (
            not reached
            and speed <= 0.02
            and self._robot_position[0] > self._puck_position[0]
        )
        reward_components = {
            "approach_progress": 4.0 * progress,
            "settle_at_target": -0.25 * speed,
            "effort": -0.01 * float(np.sum(np.square(action))),
            "time_cost": -0.01,
        }
        if waiting_on_opponent_side:
            reward_components["wrong_side_wait_penalty"] = -0.03
        if clearance_deficit > 0.0:
            reward_components["puck_clearance_penalty"] = -3.0 * clearance_deficit**2
        if puck_contact:
            reward_components["puck_collision_penalty"] = -5.0
        elif reached:
            reward_components["safe_stop_bonus"] = 2.0
        reward = float(sum(reward_components.values()))
        self._steps += 1
        self._episode_return += reward
        self._observation = self._make_observation()
        terminated = bool(reached or puck_contact)
        truncated = self._steps >= self.max_episode_steps
        info = {
            "episode_return": self._episode_return,
            "approach_distance_m": distance,
            "safe_stop": reached,
            "puck_contact": puck_contact,
            "start_scenario": self._start_scenario,
            "robot_speed_mps": speed,
            "reward_components": reward_components,
        }
        return self._observation.copy(), reward, terminated, truncated, info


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
            "approach_distance": -0.02 * distance_after,
            "approach_progress": 2.0 * (distance_before - distance_after),
            "effort": -0.005 * float(np.sum(np.square(action))),
        }
        if contact:
            reward_components["gentle_contact"] = 4.0 / (1.0 + 4.0 * relative_speed)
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
    """Find a useful striking position and keep playing until a goal or timeout."""

    SETUP_GAP_M = 0.06
    SETUP_PROGRESS_WEIGHT = 1.0
    GOAL_REWARD = 10.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        puck_length = self._rng.uniform(-0.42, -0.22)
        puck_width = self._rng.uniform(-0.18, 0.18)
        self._puck_position[:] = (puck_length, puck_width)
        self._puck_velocity[:] = 0.0
        # Vary the mallet's initial position across the robot half. Some starts
        # are already behind the puck; others require lateral/forward setup.
        # Keep a safe puck gap so reset never starts with an accidental impact.
        robot_length_min = ROBOT_LENGTH_BOUNDS_M[0]
        robot_length_max = min(ROBOT_LENGTH_BOUNDS_M[1], -0.02)
        for _ in range(32):
            candidate = np.asarray(
                (
                    self._rng.uniform(robot_length_min, robot_length_max),
                    self._rng.uniform(*ROBOT_WIDTH_BOUNDS_M),
                ),
                dtype=np.float64,
            )
            if np.linalg.norm(candidate - self._puck_position) > (
                self.MALLET_PUCK_COLLISION_DISTANCE_M + 0.06
            ):
                self._robot_position[:] = candidate
                break
        else:
            self._robot_position[:] = (
                np.clip(puck_length - 0.20, *ROBOT_LENGTH_BOUNDS_M),
                np.clip(puck_width, *ROBOT_WIDTH_BOUNDS_M),
            )
        self._robot_velocity[:] = 0.0
        self._previous_setup_distance = self._setup_distance()
        self._steps = 0
        self._episode_return = 0.0
        self._observation = self._make_observation()
        return self._observation.copy(), {}

    def _setup_distance(self) -> float:
        """Distance from mallet to a point behind the puck, relative to goal."""
        to_goal = np.asarray(
            (self.FIELD_LENGTH_M / 2.0, 0.0), dtype=np.float64
        ) - self._puck_position
        goal_direction = to_goal / max(float(np.linalg.norm(to_goal)), 1e-9)
        setup_position = self._puck_position - goal_direction * (
            self.MALLET_PUCK_COLLISION_DISTANCE_M + self.SETUP_GAP_M
        )
        return float(np.linalg.norm(self._robot_position - setup_position))

    def step(self, action: np.ndarray):
        setup_distance_before = self._previous_setup_distance
        action, contact, _relative_speed, delta_velocity, truncated = self._apply_hockey_step(action)
        setup_distance_after = self._setup_distance()
        reward_components = {
            "time_cost": -0.002,
            "effort": -0.005 * float(np.sum(np.square(action))),
        }
        # Shape movement toward a striking position, but do not make the hit
        # itself costly because the puck and the ideal setup point move on impact.
        if not contact:
            reward_components["setup_progress"] = self.SETUP_PROGRESS_WEIGHT * (
                setup_distance_before - setup_distance_after
            )
        self._previous_setup_distance = setup_distance_after
        if contact:
            to_goal = np.asarray(
                (self.FIELD_LENGTH_M / 2.0, 0.0), dtype=np.float64
            ) - self._puck_position
            goal_direction = to_goal / max(float(np.linalg.norm(to_goal)), 1e-9)
            useful_impulse = float(np.dot(delta_velocity, goal_direction))
            # Keep a poor first attempt from creating a large negative signal.
            # Good forward impulse still earns substantially more reward.
            reward_components["aimed_hit"] = 2.0 * float(
                np.clip(useful_impulse, -0.25, 2.0)
            )
            reward_components["contact_attempt"] = 0.75
            if useful_impulse > 0.1:
                reward_components["contact"] = 0.5

        goal_opening_half = self.GOAL_WIDTH_M / 2.0 - self.PUCK_RADIUS_M
        half_length = self.FIELD_LENGTH_M / 2.0
        scored_for = (
            self._puck_position[0] >= half_length - self.PUCK_RADIUS_M
            and abs(self._puck_position[1]) <= goal_opening_half
        )
        scored_against = (
            self._puck_position[0] <= -half_length + self.PUCK_RADIUS_M
            and abs(self._puck_position[1]) <= goal_opening_half
        )
        if scored_for:
            reward_components["goal_for"] = self.GOAL_REWARD
        elif scored_against:
            reward_components["goal_against"] = -self.GOAL_REWARD
        reward = float(sum(reward_components.values()))
        self._episode_return += reward
        terminated = bool(scored_for or scored_against)
        truncated = bool(truncated and not terminated)
        info = {
            "episode_return": self._episode_return,
            "robot_contact": contact,
            "puck_velocity_change_mps": delta_velocity.copy(),
            "setup_distance_m": setup_distance_after,
            "goal_scored": bool(scored_for or scored_against),
            "scored_for": "robot" if scored_for else "opponent" if scored_against else None,
            "reward_components": reward_components,
        }
        return self._observation.copy(), reward, terminated, truncated, info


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
