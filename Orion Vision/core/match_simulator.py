"""Interactive air-hockey match simulation using trained SB3 policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO, SAC

from ai.air_hockey_env import AirHockeyGymEnv
from ai.opponents.basic import BasicHit
from ai.opponents.corner import CornerAwareStrikerOpponent
from ai.opponents.experimentel import ReceiveStrikerOpponent
from ai.opponents.modular import ModularOpponent
from ai.opponents.attacker import ComplexOpponent
from ai.opponents.striker_defender import SimpleStrikerOpponent
from core.coordinate_contract import (
    ROBOT_LENGTH_BOUNDS_M,
    ROBOT_WIDTH_BOUNDS_M,
    velocity_mps_to_action,
    xy_action_to_velocity_mps,
)
from core.state_script_controller import StateScriptController

HUMAN_VS_AI = "human_vs_ai"
AI_VS_AI = "ai_vs_ai"
AI_VS_SCRIPTED = "ai_vs_scripted"
MATCH_MODES = (HUMAN_VS_AI, AI_VS_AI, AI_VS_SCRIPTED)
PLAYGROUND_CONTROLLERS = (
    "mouse",
    "sac",
    "simple_striker",
    "complex",
    "state_script",
)


def mirror_observation_for_right_player(observation: np.ndarray) -> np.ndarray:
    """Mirror a legacy 8D or physical-X/Y 12D state for the right-side policy."""
    state = np.asarray(observation, dtype=np.float32).reshape(-1)
    if state.size == 8:
        return np.asarray(
            [
                -state[0], state[1], -state[2], state[3],
                -state[6], state[7], -state[4], state[5],
            ],
            dtype=np.float32,
        )
    if state.size != 12:
        raise ValueError("observation must contain 8 or 12 values")
    # Convert physical [X=width,Y=length] pairs to legacy [length,width],
    # apply the old longitudinal mirror, then convert back to physical X/Y.
    xy_to_length_width = np.asarray(
        [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]
    )
    legacy = state[xy_to_length_width]
    mirrored_legacy = np.asarray(
        [
            -legacy[0], legacy[1], -legacy[2], legacy[3],
            -legacy[6], legacy[7], -legacy[4], legacy[5],
            legacy[4] - legacy[0], legacy[1] - legacy[5],
            -legacy[10], legacy[11],
        ],
        dtype=np.float32,
    )
    return mirrored_legacy[xy_to_length_width]


def mirror_action_for_right_player(action: np.ndarray) -> np.ndarray:
    """Mirror a normalized physical [X,Y] action for the opposite table end."""
    result = np.asarray(action, dtype=np.float32).reshape(2).copy()
    result[1] *= -1.0
    return result


def mouse_position_to_world(
    mouse_x: float,
    mouse_y: float,
    field_left: float,
    field_top: float,
    field_width: float,
    field_height: float,
    field_length_m: float = AirHockeyGymEnv.FIELD_LENGTH_M,
    field_width_m: float = AirHockeyGymEnv.FIELD_WIDTH_M,
    min_x_m: float = ROBOT_LENGTH_BOUNDS_M[0],
    max_x_m: float = ROBOT_LENGTH_BOUNDS_M[1],
    mallet_radius_m: float = AirHockeyGymEnv.MALLET_RADIUS_M,
) -> tuple[float, float]:
    """Convert a screen point into a legal left-side mallet target in meters."""
    if field_width <= 0.0 or field_height <= 0.0:
        raise ValueError("field dimensions must be positive")
    del mallet_radius_m  # Active NUC bounds already account for mallet clearance.
    x_fraction = np.clip((mouse_x - field_left) / field_width, 0.0, 1.0)
    y_fraction = np.clip((mouse_y - field_top) / field_height, 0.0, 1.0)
    x_m = (x_fraction - 0.5) * field_length_m
    y_m = (0.5 - y_fraction) * field_width_m
    legal_min_y = ROBOT_WIDTH_BOUNDS_M[0]
    legal_max_y = ROBOT_WIDTH_BOUNDS_M[1]
    return (
        float(np.clip(x_m, min_x_m, max_x_m)),
        float(np.clip(y_m, legal_min_y, legal_max_y)),
    )


def load_policy(model_path: str | Path) -> Any:
    """Load an SB3 policy whose observation space matches the 12D environment."""
    path = Path(model_path).expanduser()
    load_errors = []
    for policy_type in (PPO, SAC):
        try:
            model = policy_type.load(str(path), device="auto")
            observation_shape = getattr(model.observation_space, "shape", None)
            if observation_shape != (12,):
                raise ValueError(
                    f"model uses observation shape {observation_shape}; expected (12,)"
                )
            return model
        except Exception as exc:
            load_errors.append(f"{policy_type.__name__}: {exc}")

    raise ValueError(
        f"Could not load a compatible 12D PPO/SAC model '{path}': "
        + " | ".join(load_errors)
    )


class MatchSimulator:
    """Step a Gymnasium air-hockey match with human, learned, or scripted play."""

    def __init__(
        self,
        mode: str,
        model_a_path: str | Path | None = None,
        model_b_path: str | Path | None = None,
        seed: int | None = None,
        scripted_opponent: str = "Complex Opponent",
        opponent_speed_scale: float = 1.0,
        left_controller: str | None = None,
        right_controller: str | None = None,
    ) -> None:
        if mode not in MATCH_MODES:
            raise ValueError(f"mode must be one of: {', '.join(MATCH_MODES)}")
        self.mode = mode
        self.model_a_path = Path(model_a_path) if model_a_path else None
        self.model_b_path = Path(model_b_path) if model_b_path else None
        self.model_a = None
        self.model_b = None
        self.playground_controllers = (
            left_controller is not None or right_controller is not None
        )
        self.left_controller = left_controller
        self.right_controller = right_controller
        if self.playground_controllers:
            if left_controller not in PLAYGROUND_CONTROLLERS:
                raise ValueError(f"left_controller must be one of {PLAYGROUND_CONTROLLERS}")
            if right_controller not in PLAYGROUND_CONTROLLERS:
                raise ValueError(f"right_controller must be one of {PLAYGROUND_CONTROLLERS}")
            if left_controller == "sac":
                if self.model_a_path is None:
                    raise ValueError("A model must be selected for the left SAC controller")
                self.model_a = load_policy(self.model_a_path)
            if right_controller == "sac":
                if self.model_b_path is None:
                    raise ValueError("A model must be selected for the right SAC controller")
                self.model_b = load_policy(self.model_b_path)
        else:
            if mode in (AI_VS_AI, AI_VS_SCRIPTED):
                if self.model_a_path is None:
                    raise ValueError("Model A is required for this match mode")
                self.model_a = load_policy(self.model_a_path)
            if mode in (HUMAN_VS_AI, AI_VS_AI):
                if self.model_b_path is None:
                    raise ValueError("Model B is required for this match mode")
                self.model_b = load_policy(self.model_b_path)

        opponent_type = (
            "none"
            if self.playground_controllers
            else "complex" if mode == AI_VS_SCRIPTED else "none"
        )
        self.env = AirHockeyGymEnv(
            seed=seed,
            opponent_type=opponent_type,
            puck_start_side="opponent",
            opponent_speed_scale=opponent_speed_scale,
        )
        if mode == AI_VS_SCRIPTED:
            if scripted_opponent not in (
                "Complex Opponent",
                "Basic Hit",
                "Experimental",
                "Corner Opponent",
                "Modular Opponent",
            ):
                self.env.close()
                raise ValueError(
                    "scripted_opponent must be 'Complex Opponent', 'Basic Hit', "
                    "'Experimental', 'Corner Opponent', or 'Modular Opponent'"
                )
            if scripted_opponent == "Basic Hit":
                self.env.opponent = BasicHit()
            elif scripted_opponent == "Experimental":
                self.env.opponent = ReceiveStrikerOpponent()
            elif scripted_opponent == "Corner Opponent":
                self.env.opponent = CornerAwareStrikerOpponent()
            elif scripted_opponent == "Modular Opponent":
                self.env.opponent = ModularOpponent()
        self.scripted_opponent = scripted_opponent
        self.observation, _ = self.env.reset(seed=seed)
        self._reset_policy_states()
        self.mouse_target_m = self.env.robot_position_m.copy()
        self.right_mouse_target_m = self.env._opponent_position.copy()
        self.state_monitor = StateScriptController()
        self.left_script = self._build_playground_script(left_controller)
        self.right_script = self._build_playground_script(right_controller)
        self.elapsed_steps = 0

    @staticmethod
    def _build_playground_script(controller: str | None):
        if controller == "simple_striker":
            return SimpleStrikerOpponent()
        if controller == "complex":
            return ComplexOpponent()
        if controller == "state_script":
            return StateScriptController()
        return None

    @staticmethod
    def _predict(model: Any, observation: np.ndarray) -> np.ndarray:
        action, _ = model.predict(observation, deterministic=True)
        return np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)

    def _reset_policy_states(self) -> None:
        reset_a = getattr(self.model_a, "reset", None)
        if callable(reset_a):
            reset_a(self.observation)

        reset_b = getattr(self.model_b, "reset", None)
        if callable(reset_b):
            reset_b(mirror_observation_for_right_player(self.observation))

    def set_mouse_target(self, x_m: float, y_m: float) -> None:
        self.mouse_target_m = np.asarray(
            [
                np.clip(x_m, ROBOT_LENGTH_BOUNDS_M[0], ROBOT_LENGTH_BOUNDS_M[1]),
                np.clip(y_m, ROBOT_WIDTH_BOUNDS_M[0], ROBOT_WIDTH_BOUNDS_M[1]),
            ],
            dtype=np.float64,
        )

    def set_right_mouse_target(self, x_m: float, y_m: float) -> None:
        half_length = self.env.FIELD_LENGTH_M / 2.0
        self.right_mouse_target_m = np.asarray(
            [
                np.clip(x_m, self.env.MALLET_RADIUS_M, half_length - self.env.MALLET_RADIUS_M),
                np.clip(y_m, ROBOT_WIDTH_BOUNDS_M[0], ROBOT_WIDTH_BOUNDS_M[1]),
            ],
            dtype=np.float64,
        )

    def _playground_action(
        self,
        controller: str,
        script,
        model,
        mallet_position: np.ndarray,
        right_side: bool,
    ) -> np.ndarray:
        puck = self.env.puck_position_m
        puck_velocity = self.env.puck_velocity_mps
        mallet = np.asarray(mallet_position, dtype=np.float64).copy()
        if right_side:
            puck[0] *= -1.0
            puck_velocity[0] *= -1.0
            mallet[0] *= -1.0
        legacy_positive_end = controller in ("simple_striker", "complex")
        if legacy_positive_end:
            puck[0] *= -1.0
            puck_velocity[0] *= -1.0
            mallet[0] *= -1.0

        if controller == "mouse":
            target = (
                self.right_mouse_target_m if right_side else self.mouse_target_m
            ).copy()
            if right_side:
                target[0] *= -1.0
            local_action = np.clip((target - mallet) * 8.0, -1.0, 1.0)
        elif controller == "sac":
            observation = (
                mirror_observation_for_right_player(self.observation)
                if right_side
                else self.observation
            )
            physical_xy_action = self._predict(model, observation)
        elif controller == "state_script":
            local_action = script.select_action(
                puck, puck_velocity, mallet, self.env.DT
            )
        else:
            local_velocity = script.get_action(
                puck,
                puck_velocity,
                mallet,
                self.env.FIELD_LENGTH_M,
                self.env.FIELD_WIDTH_M,
                self.env.MALLET_RADIUS_M,
            )
            if legacy_positive_end:
                local_velocity = np.asarray(local_velocity, dtype=np.float64).copy()
                local_velocity[0] *= -1.0
            local_action = velocity_mps_to_action(local_velocity)

        if controller == "state_script":
            # StateScriptController already returns the normalized physical
            # [width, length] action; the other scripted controllers return
            # [length, width] velocities and need the conversion below.
            physical_xy_action = np.asarray(local_action, dtype=np.float32)
        elif controller != "sac":
            physical_xy_action = np.asarray(local_action, dtype=np.float32)[[1, 0]]
        if right_side:
            physical_xy_action = mirror_action_for_right_player(physical_xy_action)
        return np.clip(physical_xy_action, -1.0, 1.0)

    def _advance_playground_opponent(self, action: np.ndarray) -> None:
        target_velocity = xy_action_to_velocity_mps(action)
        half_length = self.env.FIELD_LENGTH_M / 2.0
        self.env._advance_mallet(
            self.env._opponent_position,
            self.env._opponent_velocity,
            target_velocity,
            (self.env.MALLET_RADIUS_M, half_length - self.env.MALLET_RADIUS_M),
            y_limits=ROBOT_WIDTH_BOUNDS_M,
        )

    def _human_action(self) -> np.ndarray:
        delta = self.mouse_target_m - self.env.robot_position_m
        length_width_action = np.asarray(
            np.clip(delta * 8.0, -1.0, 1.0), dtype=np.float32
        )
        return length_width_action[[1, 0]].copy()

    def _advance_model_opponent(self, action: np.ndarray) -> None:
        target_velocity = xy_action_to_velocity_mps(action)
        half_length = self.env.FIELD_LENGTH_M / 2.0
        self.env._advance_mallet(
            self.env._opponent_position,
            self.env._opponent_velocity,
            target_velocity,
            (self.env.MALLET_RADIUS_M, half_length - self.env.MALLET_RADIUS_M),
        )

    def step(self):
        """Advance one 100 Hz simulation frame and cache the new state."""
        observation = self.env.observation
        if self.playground_controllers:
            left_action = self._playground_action(
                self.left_controller,
                self.left_script,
                self.model_a,
                self.env.robot_position_m,
                right_side=False,
            )
            right_action = self._playground_action(
                self.right_controller,
                self.right_script,
                self.model_b,
                self.env._opponent_position,
                right_side=True,
            )
            self._advance_playground_opponent(right_action)
        elif self.mode == HUMAN_VS_AI:
            left_action = self._human_action()
            right_action = mirror_action_for_right_player(
                self._predict(self.model_b, mirror_observation_for_right_player(observation))
            )
            self._advance_model_opponent(right_action)
        elif self.mode == AI_VS_AI:
            left_action = self._predict(self.model_a, observation)
            right_action = mirror_action_for_right_player(
                self._predict(self.model_b, mirror_observation_for_right_player(observation))
            )
            self._advance_model_opponent(right_action)
        else:
            left_action = self._predict(self.model_a, observation)

        self.observation, reward, terminated, truncated, info = self.env.step(left_action)
        self.elapsed_steps += 1
        self.state_monitor.select_action(
            self.env.puck_position_m,
            self.env.puck_velocity_mps,
            self.env.robot_position_m,
            self.env.DT,
        )
        return self.observation.copy(), reward, terminated, truncated, info


    def reset_after_goal(self, scored_for: str | None = None) -> None:
        """Reset positions and serve from center while preserving match clock."""
        self.observation, _ = self.env.reset()
        self._reset_policy_states()
        serve_direction = 1.0 if scored_for == "robot" else -1.0
        self.env._puck_position[:] = (0.0, 0.0)
        self.env._puck_velocity[:] = (serve_direction * 0.8, 0.0)
        self.env._previous_robot_puck_distance = float(
            np.linalg.norm(self.env._puck_position - self.env._robot_position)
        )
        self.observation = self.env._make_observation()
        self._reset_policy_states()

    def reset_puck(self) -> None:
        """Place the puck at center and stop it without resetting the score."""
        self.env._puck_position[:] = (0.0, 0.0)
        self.env._puck_velocity[:] = (0.0, 0.0)
        self.env._previous_robot_puck_distance = float(
            np.linalg.norm(self.env._puck_position - self.env._robot_position)
        )
        self.observation = self.env._make_observation()
        self._reset_policy_states()

    @property
    def puck_speed_mps(self) -> float:
        return float(np.linalg.norm(self.env.puck_velocity_mps))

    @property
    def elapsed_seconds(self) -> float:
        return self.elapsed_steps * self.env.DT

    def close(self) -> None:
        self.env.close()
