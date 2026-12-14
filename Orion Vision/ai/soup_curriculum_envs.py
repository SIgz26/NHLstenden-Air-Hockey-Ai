"""Curriculum environments for the stage-0/1A/1B/3 soup pipeline.

Physics vectors are internal ``[length, width]``: length grows toward the
opponent goal, the robot's own goal sits at ``-half_length``. Policy-facing
observations and actions use physical ``[X, Y]`` order at the env boundary.
"""

from __future__ import annotations

import numpy as np

from ai.air_hockey_env import AirHockeyGymEnv
from ai.opponents.attacker import AttackerOpponent, ComplexOpponent
from ai.air_hockey_env import StaticOpponent
from core.coordinate_contract import ROBOT_LENGTH_BOUNDS_M, ROBOT_WIDTH_BOUNDS_M


def predict_width_at_length(px: float, py: float, vx: float, vy: float, target_x: float) -> float:
    """Predict puck width when it reaches target_x, reflecting on side walls."""
    half_width = AirHockeyGymEnv.FIELD_WIDTH_M / 2.0
    y_limit = half_width - AirHockeyGymEnv.PUCK_RADIUS_M
    if abs(vx) < 0.05:
        return float(np.clip(py, -y_limit, y_limit))
    time_to_x = (target_x - px) / vx
    if time_to_x < 0.0:
        return float(np.clip(py, -y_limit, y_limit))
    predicted = py + vy * time_to_x
    period = 4.0 * y_limit
    phase = (predicted + y_limit) % period
    if phase <= 2.0 * y_limit:
        reflected = -y_limit + phase
    else:
        reflected = 3.0 * y_limit - phase
    return float(np.clip(reflected, -y_limit, y_limit))


class SoupBaseEnv(AirHockeyGymEnv):
    """Stage 0: smooth movement through the workspace plus basic puck contact."""

    def __init__(self, max_episode_steps: int = 600, seed: int | None = None):
        super().__init__(
            max_episode_steps=max_episode_steps,
            seed=seed,
            reward_mode="balanced",
            opponent_type="static",
        )

    def step(self, action: np.ndarray):
        old_return = self._episode_return
        observation, base_reward, terminated, truncated, info = super().step(action)

        speed = float(np.linalg.norm(self._robot_velocity))
        distance = float(np.linalg.norm(self._puck_position - self._robot_position))
        approaching = distance < self._previous_robot_puck_distance
        flow_bonus = 0.06 * min(speed, 1.5) * (1.0 if approaching else 0.25)
        if speed < 0.05:
            flow_bonus -= 0.04
        components = dict(info["reward_components"])
        components["flow_bonus"] = flow_bonus
        reward = base_reward + flow_bonus
        self._episode_return = old_return + reward
        info["episode_return"] = self._episode_return
        info["reward_components"] = components
        return observation, reward, terminated, truncated, info


class AlignCurriculumEnv(AirHockeyGymEnv):
    """Stage 1A: intercept pucks moving toward the robot goal via lateral alignment.

    Spawns pucks at 0.4-1.3 m/s aimed at the robot goal, rewards aligning the
    mallet width with the predicted puck path, blocking contact, and penalizes
    corner stalls hard (-0.15 per step) so the branch never learns to sit in
    corners.
    """

    CORNER_STALL_PENALTY = -0.15

    def __init__(self, max_episode_steps: int = 800, seed: int | None = None):
        super().__init__(
            max_episode_steps=max_episode_steps,
            seed=seed,
            reward_mode="defensive",
            opponent_type="static",
        )
        self._previous_align_error = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        half_length = self.FIELD_LENGTH_M / 2.0
        y_limit = self.FIELD_WIDTH_M / 2.0 - self.PUCK_RADIUS_M
        puck_length = float(self._rng.uniform(-half_length * 0.85, -0.10))
        puck_width = float(self._rng.uniform(-y_limit, y_limit))
        self._puck_position[:] = (puck_length, puck_width)
        speed = float(self._rng.uniform(0.4, 1.3))
        angle = self._rng.uniform(-np.pi / 2.0, np.pi / 2.0)
        # Direction points toward the robot goal (negative length).
        self._puck_velocity[:] = (-speed * np.cos(angle), speed * np.sin(angle))
        self._robot_position[:] = (-0.55, float(self._rng.uniform(-0.15, 0.15)))
        self._robot_velocity[:] = 0.0
        self._opponent_position[:] = (half_length * 0.72, 0.0)
        self._opponent_velocity[:] = 0.0
        self._previous_align_error = self._align_error()
        self._episode_return = 0.0
        self._steps = 0
        self._observation = self._make_observation()
        return self._observation.copy(), {}

    def _align_error(self) -> float:
        target_width = predict_width_at_length(
            self._puck_position[0], self._puck_position[1],
            self._puck_velocity[0], self._puck_velocity[1],
            float(self._robot_position[0]),
        )
        return abs(float(self._robot_position[1]) - target_width)

    def step(self, action: np.ndarray):
        old_return = self._episode_return
        old_goalward_speed = max(0.0, float(self._puck_velocity[0]))
        observation, base_reward, terminated, truncated, info = super().step(action)

        align_error = self._align_error()
        effective_error = max(0.0, align_error - 0.02)
        progress = max(0.0, self._previous_align_error - effective_error)
        self._previous_align_error = align_error
        goalward = max(0.0, float(self._puck_velocity[0]))
        block_contact = (
            info.get("robot_contact")
            and (old_goalward_speed > 0.05 or goalward > 0.05)
        )
        components = dict(info["reward_components"])
        components["align"] = -3.0 * effective_error
        components["align_progress"] = 1.0 * progress
        if block_contact:
            components["block_contact"] = 3.0
        reward = base_reward + components["align"] + components["align_progress"]
        if block_contact:
            reward += components["block_contact"]
        self._episode_return = old_return + reward
        info["episode_return"] = self._episode_return
        info["reward_components"] = components
        return observation, reward, terminated, truncated, info


class HitCurriculumEnv(AirHockeyGymEnv):
    """Stage 1B: strike stationary/slow pucks on the robot half toward the opponent goal."""

    def __init__(self, max_episode_steps: int = 600, seed: int | None = None):
        super().__init__(
            max_episode_steps=max_episode_steps,
            seed=seed,
            reward_mode="aggressive",
            opponent_type="static",
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        half_length = self.FIELD_LENGTH_M / 2.0
        y_limit = self.FIELD_WIDTH_M / 2.0 - self.PUCK_RADIUS_M
        puck_length = float(self._rng.uniform(-half_length * 0.78, -0.15))
        puck_width = float(self._rng.uniform(-y_limit, y_limit))
        self._puck_position[:] = (puck_length, puck_width)
        # Mostly stationary, occasionally a slow roll.
        if self._rng.random() < 0.6:
            self._puck_velocity[:] = 0.0
        else:
            speed = float(self._rng.uniform(0.05, 0.30))
            angle = float(self._rng.uniform(-np.pi, np.pi))
            self._puck_velocity[:] = (speed * np.cos(angle), speed * np.sin(angle))
        self._robot_position[:] = (-0.55, float(self._rng.uniform(-0.15, 0.15)))
        self._robot_velocity[:] = 0.0
        self._opponent_position[:] = (half_length * 0.72, 0.0)
        self._opponent_velocity[:] = 0.0
        self._episode_return = 0.0
        self._steps = 0
        self._observation = self._make_observation()
        return self._observation.copy(), {}

    def step(self, action: np.ndarray):
        old_return = self._episode_return
        observation, base_reward, terminated, truncated, info = super().step(action)

        components = dict(info["reward_components"])
        extra = 0.0
        if info.get("robot_contact"):
            rel_speed = float(np.linalg.norm(self._robot_velocity - self._puck_velocity))
            puck_forward = float(self._puck_velocity[0])
            components["hit_speed"] = 0.6 * min(rel_speed, 2.0)
            components["puck_forward"] = 0.8 * max(0.0, puck_forward)
            extra = components["hit_speed"] + components["puck_forward"]
        reward = base_reward + extra
        self._episode_return = old_return + reward
        info["episode_return"] = self._episode_return
        info["reward_components"] = components
        return observation, reward, terminated, truncated, info


class MatchMixEnv(AirHockeyGymEnv):
    """Stage 3: mixed-opponent match env with an aim-at-goal bonus.

    Opponent mix per reset: 40% static, 40% attacker (SimpleStriker style),
    20% complex. The aim bonus rewards strikes that send the puck toward the
    opponent goal opening, on top of the regular goal rewards.
    """

    MIX = (("static", 0.4), ("attacker", 0.4), ("complex", 0.2))

    def __init__(self, max_episode_steps: int = 1000, seed: int | None = None,
                 aim_bonus_weight: float = 1.2):
        super().__init__(
            max_episode_steps=max_episode_steps,
            seed=seed,
            reward_mode="balanced",
            opponent_type="complex",
        )
        self.aim_bonus_weight = aim_bonus_weight
        self._opponent_weights = [weight for _, weight in self.MIX]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = super().reset(seed=seed, options=options)
        chosen = str(self._rng.choice([name for name, _ in self.MIX], p=self._opponent_weights))
        if chosen == "static":
            self.opponent = StaticOpponent()
        elif chosen == "attacker":
            self.opponent = AttackerOpponent()
        else:
            self.opponent = ComplexOpponent()
        self.opponent_type = chosen
        return observation, info

    def step(self, action: np.ndarray):
        old_return = self._episode_return
        observation, base_reward, terminated, truncated, info = super().step(action)

        components = dict(info["reward_components"])
        aim_bonus = 0.0
        if info.get("robot_contact"):
            puck_forward = float(self._puck_velocity[0])
            if puck_forward > 0.2:
                goal_x = self.FIELD_LENGTH_M / 2.0
                predicted_width = predict_width_at_length(
                    self._puck_position[0], self._puck_position[1],
                    self._puck_velocity[0], self._puck_velocity[1],
                    goal_x,
                )
                goal_half = self.GOAL_WIDTH_M / 2.0
                aim_quality = max(0.0, 1.0 - abs(predicted_width) / goal_half)
                aim_bonus = self.aim_bonus_weight * min(puck_forward, 2.0) * aim_quality
        components["aim_bonus"] = aim_bonus
        reward = base_reward + aim_bonus
        self._episode_return = old_return + reward
        info["episode_return"] = self._episode_return
        info["reward_components"] = components
        return observation, reward, terminated, truncated, info
