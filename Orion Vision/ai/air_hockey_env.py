"""Gymnasium air-hockey simulation with SI-unit rigid-body dynamics."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from core.coordinate_contract import (
    CONTROL_DT_S,
    FIELD_LENGTH_M as CONTRACT_FIELD_LENGTH_M,
    FIELD_WIDTH_M as CONTRACT_FIELD_WIDTH_M,
    GOAL_WIDTH_M as CONTRACT_GOAL_WIDTH_M,
    MALLET_DIAMETER_M as CONTRACT_MALLET_DIAMETER_M,
    MALLET_FORWARD_MAX_SPEED_MPS,
    MALLET_LATERAL_MAX_SPEED_MPS,
    MALLET_MAX_ACCELERATION_MPS2,
    MALLET_PUCK_COLLISION_DISTANCE_M as CONTRACT_MALLET_PUCK_COLLISION_DISTANCE_M,
    MALLET_RADIUS_M as CONTRACT_MALLET_RADIUS_M,
    MALLET_REVERSE_MAX_SPEED_MPS,
    MAX_RELATIVE_SPEED_MPS as CONTRACT_MAX_RELATIVE_SPEED_MPS,
    MOTOR_MAX_SPEED_MPS,
    PUCK_MAX_SPEED_MPS as CONTRACT_PUCK_MAX_SPEED_MPS,
    PUCK_DIAMETER_M as CONTRACT_PUCK_DIAMETER_M,
    PUCK_RADIUS_M as CONTRACT_PUCK_RADIUS_M,
    ROBOT_LENGTH_BOUNDS_M,
    ROBOT_WIDTH_BOUNDS_M,
    apply_nuc_edge_guard,
    physical_xy_state_to_observation,
    xy_action_to_velocity_mps,
)
from ai.opponents.attacker import AttackerOpponent, ComplexOpponent


class StaticOpponent:
    """Simple non-moving opponent placeholder for curriculum stages."""

    def get_action(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        opponent_pos: np.ndarray,
        field_length: float,
        field_width: float,
        mallet_radius: float,
    ) -> np.ndarray:
        return np.zeros(2, dtype=np.float64)


class AirHockeyGymEnv(gym.Env[np.ndarray, np.ndarray]):
    """Air-hockey physics with a 12D normalized SimBridge observation.

    Policy observations and actions use physical ``[X, Y]`` order: X is table
    width / PLC X, and Y is table length / PLC Y. Physics are stored internally
    as ``[length, width]`` and converted at the policy boundary. Relative values
    describe the puck relative to the robot mallet. Positions use meters and
    velocities use m/s. Observation positions are
    normalized by field half-dimensions, relative positions by the full field
    dimensions, puck speeds by ``MAX_PUCK_SPEED_MPS``, and relative speeds by
    the maximum combined puck and mallet speed. Actions request normalized
    target velocity for the robot mallet.
    """

    REWARD_MODES = ("aggressive", "balanced", "defensive")
    REWARD_PROFILES = {
        "aggressive": {
            "base": -0.02,
            "clear_bonus": 0.8,
            "robot_contact": 0.6,
            "forward_impulse_weight": 0.7,
            "goal_for": 60.0,
            "goal_against": -40.0,
            "wall_penalty": 0.05,
            "defensive_alignment": 0.004,
            "home_bonus": 0.004,
            "opponent_contact_penalty": 0.05,
        },
        "balanced": {
            "base": -0.02,
            "clear_bonus": 1.0,
            "robot_contact": 0.45,
            "forward_impulse_weight": 0.5,
            "goal_for": 50.0,
            "goal_against": -50.0,
            "wall_penalty": 0.05,
            "defensive_alignment": 0.008,
            "home_bonus": 0.008,
            "opponent_contact_penalty": 0.10,
        },
        "defensive": {
            "base": -0.02,
            "clear_bonus": 1.2,
            "robot_contact": 0.35,
            "forward_impulse_weight": 0.35,
            "goal_for": 45.0,
            "goal_against": -65.0,
            "wall_penalty": 0.06,
            "defensive_alignment": 0.012,
            "home_bonus": 0.012,
            "opponent_contact_penalty": 0.15,
        },
    }
    metadata = {"render_modes": []}

    FIELD_LENGTH_M = CONTRACT_FIELD_LENGTH_M
    FIELD_WIDTH_M = CONTRACT_FIELD_WIDTH_M
    GOAL_WIDTH_M = CONTRACT_GOAL_WIDTH_M
    PUCK_DIAMETER_M = CONTRACT_PUCK_DIAMETER_M
    PUCK_RADIUS_M = CONTRACT_PUCK_RADIUS_M
    PUCK_MASS_KG = 0.020
    MALLET_DIAMETER_M = CONTRACT_MALLET_DIAMETER_M
    MALLET_RADIUS_M = CONTRACT_MALLET_RADIUS_M
    MALLET_PUCK_COLLISION_DISTANCE_M = CONTRACT_MALLET_PUCK_COLLISION_DISTANCE_M
    MALLET_MASS_KG = 0.110
    ROBOT_LENGTH_BOUNDS_M = ROBOT_LENGTH_BOUNDS_M
    ROBOT_WIDTH_BOUNDS_M = ROBOT_WIDTH_BOUNDS_M
    RESTITUTION = 0.85
    WALL_DAMPING = 0.90
    MAX_MALLET_ACCELERATION_MPS2 = MALLET_MAX_ACCELERATION_MPS2
    MAX_MALLET_SPEED_MPS = MALLET_FORWARD_MAX_SPEED_MPS
    MAX_PUCK_SPEED_MPS = CONTRACT_PUCK_MAX_SPEED_MPS
    MAX_RELATIVE_SPEED_MPS = CONTRACT_MAX_RELATIVE_SPEED_MPS
    PUCK_AIR_FRICTION = 0.005
    DT = CONTROL_DT_S
    CONTACT_SLOP_M = 1e-5

    VALID_OPPONENT_TYPES = ("none", "static", "complex")
    # This is deliberately a simulation-only difficulty control.  It scales
    # the scripted controller request before the normal simulated mallet
    # dynamics; it is not a PLC or robot velocity limit.
    OPPONENT_SPEED_SCALE_BOUNDS = (0.0, 1.0)

    def __init__(
        self,
        max_episode_steps: int = 1000,
        seed: int | None = None,
        reward_mode: str = "aggressive",
        opponent_type: str = "complex",
        puck_start_side: str = "opponent",
        opponent_speed_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be at least 1")
        self.reward_mode = self._resolve_reward_mode(reward_mode)
        self.opponent_type = self._resolve_opponent_type(opponent_type)
        self.opponent_speed_scale = self._resolve_opponent_speed_scale(opponent_speed_scale)
        if puck_start_side not in ("robot", "opponent"):
            raise ValueError("puck_start_side must be 'robot' or 'opponent'")
        self.puck_start_side = puck_start_side
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(12,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.max_episode_steps = int(max_episode_steps)
        self._rng = np.random.default_rng(seed)
        self._puck_position = np.zeros(2, dtype=np.float64)
        self._puck_velocity = np.zeros(2, dtype=np.float64)
        self._robot_position = np.zeros(2, dtype=np.float64)
        self._robot_velocity = np.zeros(2, dtype=np.float64)
        self._opponent_position = np.zeros(2, dtype=np.float64)
        self._opponent_velocity = np.zeros(2, dtype=np.float64)
        self._steps = 0
        self._episode_return = 0.0
        self._previous_robot_puck_distance = 0.0
        self._robot_touched_puck_recently = False
        self._observation = np.zeros(12, dtype=np.float32)
        self.opponent = self._build_opponent(self.opponent_type)

    @staticmethod
    def _resolve_reward_mode(reward_mode: str) -> str:
        mode = str(reward_mode).strip().lower()
        if mode not in AirHockeyGymEnv.REWARD_MODES:
            valid_modes = ", ".join(AirHockeyGymEnv.REWARD_MODES)
            raise ValueError(f"reward_mode must be one of: {valid_modes}")
        return mode

    @staticmethod
    def _resolve_opponent_type(opponent_type: str) -> str:
        value = str(opponent_type).strip().lower()
        if value not in AirHockeyGymEnv.VALID_OPPONENT_TYPES:
            valid_types = ", ".join(AirHockeyGymEnv.VALID_OPPONENT_TYPES)
            raise ValueError(f"opponent_type must be one of: {valid_types}")
        return value

    @classmethod
    def _resolve_opponent_speed_scale(cls, opponent_speed_scale: float) -> float:
        value = float(opponent_speed_scale)
        minimum, maximum = cls.OPPONENT_SPEED_SCALE_BOUNDS
        if not np.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(
                f"opponent_speed_scale must be between {minimum} and {maximum}"
            )
        return value

    @staticmethod
    def _build_opponent(opponent_type: str):
        if opponent_type == "none":
            return None
        if opponent_type == "static":
            return StaticOpponent()
        return ComplexOpponent()

    @property
    def observation(self) -> np.ndarray:
        """Return a copy of the current normalized observation."""
        return self._observation.copy()

    @property
    def puck_position_m(self) -> np.ndarray:
        """Current puck center in meters."""
        return self._puck_position.copy()

    @property
    def puck_velocity_mps(self) -> np.ndarray:
        """Current puck velocity in m/s."""
        return self._puck_velocity.copy()

    @property
    def robot_position_m(self) -> np.ndarray:
        """Current robot mallet center in meters."""
        return self._robot_position.copy()

    @property
    def robot_velocity_mps(self) -> np.ndarray:
        """Current robot mallet velocity in m/s."""
        return self._robot_velocity.copy()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        half_length = self.FIELD_LENGTH_M / 2.0
        puck_min_x, puck_max_x = (0.15, max(0.25, half_length * 0.70))
        puck_x = self._rng.uniform(puck_min_x, puck_max_x)
        if self.puck_start_side == "robot":
            puck_x = -puck_x
        self._puck_position[:] = (
            puck_x,
            self._rng.uniform(-0.22, 0.22),
        )
        speed = self._rng.uniform(0.35, 1.2)
        angle = self._rng.uniform(-np.pi / 2.0, np.pi / 2.0)
        direction = 1.0 if self.puck_start_side == "robot" else -1.0
        self._puck_velocity[:] = (
            direction * speed * np.cos(angle),
            speed * np.sin(angle),
        )
        self._robot_position[:] = (-0.55, self._rng.uniform(-0.15, 0.15))
        self._robot_velocity[:] = 0.0
        if self.opponent_type == "static":
            self._opponent_position[:] = (half_length * 0.72, 0.0)
        else:
            self._opponent_position[:] = (half_length * 0.72, self._rng.uniform(-0.15, 0.15))
        self._opponent_velocity[:] = 0.0
        self._steps = 0
        self._episode_return = 0.0
        self._previous_robot_puck_distance = float(
            np.linalg.norm(self._puck_position - self._robot_position)
        )
        self._robot_touched_puck_recently = False
        self._observation = self._make_observation()
        return self._observation.copy(), {}

    def step(self, action: np.ndarray):
        raw_target_velocity = xy_action_to_velocity_mps(action)
        target_velocity = apply_nuc_edge_guard(
            self._robot_position,
            self._robot_velocity,
            raw_target_velocity,
        )
        # Apply this policy action during this step. Mallet acceleration and
        # speed limits still model actuator dynamics without an extra hidden
        # one-step command queue.
        applied_target_velocity = target_velocity

        self._steps += 1
        previous_puck_x = float(self._puck_position[0])
        previous_robot_puck_distance = self._previous_robot_puck_distance
        half_length = self.FIELD_LENGTH_M / 2.0
        half_width = self.FIELD_WIDTH_M / 2.0
        max_y = ROBOT_WIDTH_BOUNDS_M[1]

        # 1. Verplaats mallets
        self._advance_mallet(
            self._robot_position,
            self._robot_velocity,
            applied_target_velocity,
            ROBOT_LENGTH_BOUNDS_M,
            y_limits=ROBOT_WIDTH_BOUNDS_M,
        )

        if self.opponent_type == "complex" and self.opponent is not None:
            desired_opponent_vel = self.opponent.get_action(
                self._puck_position, self._puck_velocity, self._opponent_position,
                self.FIELD_LENGTH_M, self.FIELD_WIDTH_M, self.MALLET_RADIUS_M
            )
            desired_opponent_vel = np.asarray(desired_opponent_vel, dtype=np.float64) * self.opponent_speed_scale
            self._advance_mallet(self._opponent_position, self._opponent_velocity, desired_opponent_vel,
                                 (self.MALLET_RADIUS_M, half_length - self.MALLET_RADIUS_M))
        elif self.opponent_type == "static":
            self._opponent_position[:] = (half_length * 0.72, 0.0)
            self._opponent_velocity[:] = 0.0

        # 2. Physics update
        self._puck_position += self._puck_velocity * self.DT
        self._resolve_puck_walls()
        self._puck_velocity *= 1.0 - self.PUCK_AIR_FRICTION * self.DT

        # Bewaar relatieve snelheid voor impact berekening
        rel_vel_before = float(np.linalg.norm(self._robot_velocity - self._puck_velocity))
        puck_forward_speed_before_contact = float(self._puck_velocity[0])

        robot_contact = self._resolve_mallet_puck_collision(self._robot_position, self._robot_velocity)
        puck_forward_speed_after_contact = float(self._puck_velocity[0])
        forward_impulse = (
            max(0.0, puck_forward_speed_after_contact - puck_forward_speed_before_contact)
            if robot_contact
            else 0.0
        )
        backward_impulse = (
            max(0.0, puck_forward_speed_before_contact - puck_forward_speed_after_contact)
            if robot_contact
            else 0.0
        )
        opponent_contact = self._resolve_mallet_puck_collision(self._opponent_position, self._opponent_velocity)
        self._resolve_puck_walls()

        if robot_contact:
            self._robot_touched_puck_recently = True
        if opponent_contact:
            self._robot_touched_puck_recently = False

        # 3. Status updates
        goal_opening_half = self.GOAL_WIDTH_M / 2.0 - self.PUCK_RADIUS_M
        scored_right = (self._puck_position[0] >= half_length - self.PUCK_RADIUS_M and abs(self._puck_position[1]) <= goal_opening_half)
        scored_left = (self._puck_position[0] <= -half_length + self.PUCK_RADIUS_M and abs(self._puck_position[1]) <= goal_opening_half)
        current_robot_puck_distance = float(np.linalg.norm(self._puck_position - self._robot_position))

        reward, reward_components = self._compute_step_reward(
            action=action,
            raw_target_velocity=raw_target_velocity,
            previous_puck_x=previous_puck_x,
            previous_robot_puck_distance=previous_robot_puck_distance,
            current_robot_puck_distance=current_robot_puck_distance,
            rel_vel_before=rel_vel_before,
            robot_contact=robot_contact,
            forward_impulse=forward_impulse,
            backward_impulse=backward_impulse,
            puck_forward_speed_after_contact=puck_forward_speed_after_contact,
            opponent_contact=opponent_contact,
            scored_right=scored_right,
            scored_left=scored_left,
            half_length=half_length,
            half_width=half_width,
            max_y=max_y,
        )

        # Afsluiting step
        self._previous_robot_puck_distance = current_robot_puck_distance
        self._episode_return += reward
        self._observation = self._make_observation()

        terminated = bool(scored_right or scored_left)
        truncated = self._steps >= self.max_episode_steps

        info = {
            "goal_scored": bool(scored_right or scored_left),
            "scored_for": "robot" if scored_right else "opponent" if scored_left else None,
            "robot_contact": robot_contact,
            "opponent_contact": opponent_contact,
            "episode_return": self._episode_return,
            "reward_components": reward_components,
        }

        return self._observation.copy(), float(reward), terminated, truncated, info

    def _compute_step_reward(
        self,
        *,
        action: np.ndarray,
        raw_target_velocity: np.ndarray,
        previous_puck_x: float,
        previous_robot_puck_distance: float,
        current_robot_puck_distance: float,
        rel_vel_before: float,
        robot_contact: bool,
        forward_impulse: float,
        backward_impulse: float,
        puck_forward_speed_after_contact: float,
        opponent_contact: bool,
        scored_right: bool,
        scored_left: bool,
        half_length: float,
        half_width: float,
        max_y: float,
    ) -> tuple[float, dict[str, float]]:
        """Compute decomposed step reward from verified collision and boundary state."""
        reward_profile = self.REWARD_PROFILES[self.reward_mode]
        reward_components: dict[str, float] = {
            "base": float(reward_profile["base"]),
        }

        if (
            previous_puck_x < 0.0
            and self._puck_position[0] >= 0.0
            and self._robot_touched_puck_recently
            and self._puck_velocity[0] > 0.3
        ):
            reward_components["clear_bonus"] = float(reward_profile["clear_bonus"])
            self._robot_touched_puck_recently = False

        if self._puck_position[0] < 0.0:
            y_diff = abs(float(self._robot_position[1] - self._puck_position[1]))
            alignment = max(0.0, 1.0 - (y_diff / half_width))
            reward_components["defensive_alignment"] = (
                reward_profile["defensive_alignment"] * alignment
            )

        wall_penalty_total = 0.0
        wall_push_total = 0.0
        # 1. Wand penalty & buffer voor zijwanden (Y-as uitersten)
        y_threshold = 0.08
        current_y_abs = abs(float(self._robot_position[1]))
        if current_y_abs > (max_y - y_threshold):
            y_proximity = (current_y_abs - (max_y - y_threshold)) / y_threshold
            wall_penalty_total -= (reward_profile["wall_penalty"] * 2.5) * max(0.0, y_proximity)
            pushing_into_side_wall = (
                self._robot_position[1] > 0.0 and raw_target_velocity[1] > 0.1
            ) or (self._robot_position[1] < 0.0 and raw_target_velocity[1] < -0.1)
            if pushing_into_side_wall:
                wall_push_total -= 0.10 * (
                    abs(float(raw_target_velocity[1])) / MALLET_LATERAL_MAX_SPEED_MPS
                )

        # 2a. Wand penalty voor voorwaartse middellijn grens
        x_limit_front = ROBOT_LENGTH_BOUNDS_M[1]
        front_threshold = 0.08
        if self._robot_position[0] > (x_limit_front - front_threshold):
            front_proximity = (
                self._robot_position[0] - (x_limit_front - front_threshold)
            ) / front_threshold
            wall_penalty_total -= (reward_profile["wall_penalty"] * 2.5) * max(
                0.0, front_proximity
            )
            if raw_target_velocity[0] > 0.1:
                wall_push_total -= 0.10 * (
                    float(raw_target_velocity[0]) / MALLET_FORWARD_MAX_SPEED_MPS
                )

        # 2b. Wand penalty voor achterwand / eigen doel
        x_limit_back = ROBOT_LENGTH_BOUNDS_M[0]
        back_threshold = 0.08
        if self._robot_position[0] < (x_limit_back + back_threshold):
            back_proximity = (
                (x_limit_back + back_threshold) - self._robot_position[0]
            ) / back_threshold
            wall_penalty_total -= (reward_profile["wall_penalty"] * 2.5) * max(
                0.0, back_proximity
            )
            if raw_target_velocity[0] < -0.1:
                wall_push_total -= 0.10 * (
                    abs(float(raw_target_velocity[0])) / MALLET_REVERSE_MAX_SPEED_MPS
                )

        if wall_penalty_total:
            reward_components["wall_proximity"] = wall_penalty_total
        if wall_push_total:
            reward_components["wall_push"] = wall_push_total

        if robot_contact:
            if forward_impulse > 0.0 or puck_forward_speed_after_contact > 0.0:
                impact_strength = 0.5 + min(1.0, rel_vel_before / 1.5)
                reward_components["robot_contact"] = (
                    reward_profile["robot_contact"] * impact_strength
                )
                reward_components["forward_impulse"] = (
                    reward_profile["forward_impulse_weight"] * min(forward_impulse, 2.0)
                )
            elif backward_impulse > 0.1 and puck_forward_speed_after_contact < 0.0:
                reward_components["own_goal_hit_penalty"] = -0.25 * min(backward_impulse, 1.5)

        # 3. Positionering als puck op de helft van de tegenstander is
        if self._puck_position[0] >= 0.0:
            if self._robot_position[0] > -0.35:
                penalty = 0.02
                if self._robot_position[0] > -0.25:
                    penalty += 0.08 * ((self._robot_position[0] - (-0.25)) / 0.10)
                reward_components["forward_wait_penalty"] = -penalty
            elif self._robot_position[0] < -0.50:
                home_x = -half_length * 0.70
                dist_to_home = abs(float(self._robot_position[0] - home_x))
                reward_components["home_positioning"] = (
                    reward_profile["home_bonus"] * max(0.0, 1.0 - (dist_to_home / 0.20))
                )

        action_sq = float(np.sum(np.square(np.clip(action, -1.0, 1.0))))
        reward_components["action_regularization"] = -0.005 * action_sq

        near_back_wall = abs(float(self._robot_position[0] + half_length)) < 0.05
        near_side_wall = abs(float(self._robot_position[1])) > (max_y - 0.05)
        if (near_back_wall or near_side_wall) and np.linalg.norm(self._robot_velocity) < 0.05:
            if previous_robot_puck_distance <= current_robot_puck_distance:
                reward_components["corner_stall_penalty"] = -0.02

        if opponent_contact:
            reward_components["opponent_contact_penalty"] = -reward_profile[
                "opponent_contact_penalty"
            ]

        if scored_right:
            reward_components["goal"] = float(reward_profile["goal_for"])
        elif scored_left:
            reward_components["goal"] = float(reward_profile["goal_against"])

        reward = float(sum(reward_components.values()))
        return reward, reward_components




    def _advance_mallet(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        target_velocity: np.ndarray,
        x_limits: tuple[float, float],
        y_limits: tuple[float, float] | None = None,
    ) -> None:
        """Apply H-bot motor acceleration/speed limits and integrate a mallet."""
        velocity_delta = target_velocity - velocity
        delta_motor_speed = abs(float(velocity_delta[0])) + abs(
            float(velocity_delta[1])
        )
        max_delta_speed = self.MAX_MALLET_ACCELERATION_MPS2 * self.DT
        if delta_motor_speed > max_delta_speed:
            velocity_delta *= max_delta_speed / delta_motor_speed
        velocity += velocity_delta
        motor_speed = abs(float(velocity[0])) + abs(float(velocity[1]))
        if motor_speed > MOTOR_MAX_SPEED_MPS:
            velocity *= MOTOR_MAX_SPEED_MPS / motor_speed

        position += velocity * self.DT
        if position[0] <= x_limits[0]:
            position[0] = x_limits[0]
            if velocity[0] < 0.0:
                velocity[0] = 0.0
        elif position[0] >= x_limits[1]:
            position[0] = x_limits[1]
            if velocity[0] > 0.0:
                velocity[0] = 0.0

        if y_limits is None:
            y_limits = (
                -self.FIELD_WIDTH_M / 2.0 + self.MALLET_RADIUS_M,
                self.FIELD_WIDTH_M / 2.0 - self.MALLET_RADIUS_M,
            )
        if position[1] <= y_limits[0]:
            position[1] = y_limits[0]
            if velocity[1] < 0.0:
                velocity[1] = 0.0
        elif position[1] >= y_limits[1]:
            position[1] = y_limits[1]
            if velocity[1] > 0.0:
                velocity[1] = 0.0

    def _resolve_puck_walls(self) -> None:
        """Reflect the puck center at radius-adjusted wall positions."""
        y_limit = self.FIELD_WIDTH_M / 2.0 - self.PUCK_RADIUS_M
        if self._puck_position[1] > y_limit:
            self._puck_position[1] = y_limit
            self._puck_velocity[1] = -abs(self._puck_velocity[1]) * self.WALL_DAMPING
        elif self._puck_position[1] < -y_limit:
            self._puck_position[1] = -y_limit
            self._puck_velocity[1] = abs(self._puck_velocity[1]) * self.WALL_DAMPING

        half_length = self.FIELD_LENGTH_M / 2.0
        x_limit = half_length - self.PUCK_RADIUS_M
        inside_goal = abs(float(self._puck_position[1])) <= self.GOAL_WIDTH_M / 2.0 - self.PUCK_RADIUS_M
        if not inside_goal:
            if self._puck_position[0] > x_limit:
                self._puck_position[0] = x_limit
                self._puck_velocity[0] = -abs(self._puck_velocity[0]) * self.WALL_DAMPING
            elif self._puck_position[0] < -x_limit:
                self._puck_position[0] = -x_limit
                self._puck_velocity[0] = abs(self._puck_velocity[0]) * self.WALL_DAMPING

    def _resolve_mallet_puck_collision(
        self,
        mallet_position: np.ndarray,
        mallet_velocity: np.ndarray,
    ) -> bool:
        """Resolve an elastic circle impact and remove puck/mallet overlap."""
        displacement = self._puck_position - mallet_position
        distance = float(np.linalg.norm(displacement))
        combined_radius = self.MALLET_PUCK_COLLISION_DISTANCE_M
        if distance > combined_radius:
            return False

        if distance > 1e-12:
            normal = displacement / distance
        else:
            relative = self._puck_velocity - mallet_velocity
            relative_speed = float(np.linalg.norm(relative))
            normal = relative / relative_speed if relative_speed > 1e-12 else np.asarray((1.0, 0.0))

        overlap = combined_radius - distance
        if overlap > 0.0:
            self._puck_position += normal * (overlap + self.CONTACT_SLOP_M)

        relative_velocity = self._puck_velocity - mallet_velocity
        normal_speed = float(np.dot(relative_velocity, normal))
        if normal_speed >= 0.0:
            return False

        inverse_mass_sum = 1.0 / self.PUCK_MASS_KG + 1.0 / self.MALLET_MASS_KG
        impulse_magnitude = -(1.0 + self.RESTITUTION) * normal_speed / inverse_mass_sum
        impulse = impulse_magnitude * normal
        self._puck_velocity += impulse / self.PUCK_MASS_KG
        mallet_velocity -= impulse / self.MALLET_MASS_KG
        puck_speed = float(np.linalg.norm(self._puck_velocity))
        if puck_speed > self.MAX_PUCK_SPEED_MPS:
            self._puck_velocity *= self.MAX_PUCK_SPEED_MPS / puck_speed
        return True

    def _make_observation(self) -> np.ndarray:
        """Return the normalized 12D observation in physical X/Y order."""
        return physical_xy_state_to_observation(
            self._puck_position,
            self._puck_velocity,
            self._opponent_position,
            self._robot_position,
            self._robot_velocity,
        )
