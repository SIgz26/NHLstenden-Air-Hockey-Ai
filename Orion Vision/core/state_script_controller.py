"""Rule-based table-state controller used by the Playground prototype."""

from __future__ import annotations

import numpy as np

from core.coordinate_contract import (
    FIELD_LENGTH_M,
    FIELD_WIDTH_M,
    MALLET_LATERAL_MAX_SPEED_MPS,
    MALLET_PUCK_COLLISION_DISTANCE_M,
    MALLET_REVERSE_MAX_SPEED_MPS,
    MALLET_FORWARD_MAX_SPEED_MPS,
    ROBOT_LENGTH_BOUNDS_M,
    ROBOT_WIDTH_BOUNDS_M,
    velocity_mps_to_action,
)


class StateScriptController:
    """Select one table state and issue one simple motion command per step.

    Positions use environment axes ``[length, width]``. The longitudinal axis
    is mirrored before entering this controller for the right-side player, so
    each instance sees its own goal at negative length.
    """

    HIGH_INCOMING_SPEED_MPS = 0.8
    LOW_PUCK_SPEED_MPS = 0.25
    DWELL_THRESHOLD_S = 0.35
    X_MINUS_WALL_DEPTH_MM = 100.0
    X_PLUS_WALL_DEPTH_MM = 100.0
    BACK_WALL_DEPTH_MM = 100.0
    ATTACK_FIELD_BACK_OFFSET_MM = 100.0
    ATTACK_FIELD_LENGTH_MM = 650.0

    def __init__(
        self,
        *,
        high_incoming_speed_mps: float | None = None,
        low_puck_speed_mps: float | None = None,
        dwell_threshold_s: float | None = None,
        attack_field_length_mm: float | None = None,
        attack_field_back_offset_mm: float | None = None,
        x_minus_wall_depth_mm: float | None = None,
        x_plus_wall_depth_mm: float | None = None,
        back_wall_depth_mm: float | None = None,
    ) -> None:
        self.high_incoming_speed_mps = float(
            high_incoming_speed_mps or self.HIGH_INCOMING_SPEED_MPS
        )
        self.low_puck_speed_mps = float(
            low_puck_speed_mps or self.LOW_PUCK_SPEED_MPS
        )
        self.dwell_threshold_s = float(
            dwell_threshold_s or self.DWELL_THRESHOLD_S
        )
        self.attack_field_length_mm = float(
            attack_field_length_mm or self.ATTACK_FIELD_LENGTH_MM
        )
        self.attack_field_back_offset_mm = float(
            attack_field_back_offset_mm or self.ATTACK_FIELD_BACK_OFFSET_MM
        )
        self.x_minus_wall_depth_mm = float(
            x_minus_wall_depth_mm or self.X_MINUS_WALL_DEPTH_MM
        )
        self.x_plus_wall_depth_mm = float(
            x_plus_wall_depth_mm or self.X_PLUS_WALL_DEPTH_MM
        )
        self.back_wall_depth_mm = float(
            back_wall_depth_mm or self.BACK_WALL_DEPTH_MM
        )
        self.state_name = "STATE_WAIT"
        self.active_zones: tuple[str, ...] = ()
        self.dwell_time_s = 0.0
        self._dwell_zone_key: tuple[str, ...] | None = None

    def reset(self) -> None:
        self.state_name = "STATE_WAIT"
        self.active_zones = ()
        self.dwell_time_s = 0.0
        self._dwell_zone_key = None

    def select_action(
        self,
        puck_position_m: np.ndarray,
        puck_velocity_mps: np.ndarray,
        mallet_position_m: np.ndarray,
        dt_s: float,
    ) -> np.ndarray:
        """Return normalized physical ``[width, length]`` action for one step."""
        puck = np.asarray(puck_position_m, dtype=np.float64).reshape(2)
        puck_velocity = np.asarray(puck_velocity_mps, dtype=np.float64).reshape(2)
        mallet = np.asarray(mallet_position_m, dtype=np.float64).reshape(2)
        puck_speed = float(np.linalg.norm(puck_velocity))
        zones = self._find_active_zones(puck)
        if zones != self._dwell_zone_key:
            self._dwell_zone_key = zones
            self.dwell_time_s = 0.0
        else:
            self.dwell_time_s += max(0.0, float(dt_s))
        self.active_zones = zones

        if "ACHTERWAND" in zones:
            self.state_name = "STATE_BACKWALL_CLEAR"
            return self._clear_wall_action(puck, puck_velocity, mallet, back_wall=True)

        if "VERDEDIGINGSVELD" in zones:
            self.state_name = "STATE_DEFEND_TRACK"
            return self._track_action(puck, puck_velocity, mallet, line_x=-0.22)

        if "ZIJWAND X-" in zones or "ZIJWAND X+" in zones:
            self.state_name = "STATE_SIDEWALL_PLAY"
            return self._clear_wall_action(puck, puck_velocity, mallet, back_wall=False)

        if "HOLD_LINE" in zones:
            self.state_name = "STATE_HOLD_LINE"
            return self._track_action(puck, puck_velocity, mallet, line_x=-0.09)

        if "AANVALSVELD" not in zones:
            self.state_name = "STATE_TRACK_ALIGN"
            return self._track_action(puck, puck_velocity, mallet, line_x=-0.24)

        if (
            puck_velocity[0] <= -self.high_incoming_speed_mps
            and puck_speed >= self.high_incoming_speed_mps
        ):
            self.state_name = "STATE_INTERCEPT"
            return self._track_action(puck, puck_velocity, mallet, line_x=-0.22)

        if (
            puck_speed <= self.low_puck_speed_mps
            or self.dwell_time_s >= self.dwell_threshold_s
        ):
            behind = self._behind_puck_target(puck, lateral_offset=0.0)
            if np.linalg.norm(behind - mallet) > 0.10:
                self.state_name = "STATE_POSITION_BEHIND"
                return self._move_to(mallet, behind)
            self.state_name = "STATE_ATTACK_SHOT"
            return self._velocity_action(1.0, float(np.clip(-puck[1] * 1.2, -0.5, 0.5)))

        self.state_name = "STATE_TRACK_ALIGN"
        return self._track_action(puck, puck_velocity, mallet, line_x=-0.24)

    def _find_active_zones(self, puck: np.ndarray) -> tuple[str, ...]:
        x, y = map(float, puck)
        half_length = FIELD_LENGTH_M / 2.0
        half_width = FIELD_WIDTH_M / 2.0
        back_depth = self.back_wall_depth_mm / 1000.0
        attack_start = -half_length + self.attack_field_back_offset_mm / 1000.0
        attack_end = attack_start + self.attack_field_length_mm / 1000.0
        zones: list[str] = []

        if x >= 0.0:
            zones.append("VERDEDIGINGSVELD")
            return tuple(zones)

        if x <= -half_length + back_depth:
            zones.append("ACHTERWAND")
        elif attack_start <= x < attack_end:
            zones.append("AANVALSVELD")
        else:
            zones.append("HOLD_LINE")

        if y <= -half_width + self.x_minus_wall_depth_mm / 1000.0:
            zones.append("ZIJWAND X-")
        if y >= half_width - self.x_plus_wall_depth_mm / 1000.0:
            zones.append("ZIJWAND X+")
        return tuple(zones)

    def _track_action(
        self,
        puck: np.ndarray,
        puck_velocity: np.ndarray,
        mallet: np.ndarray,
        *,
        line_x: float,
    ) -> np.ndarray:
        crossing_y = self._predict_lateral_crossing(puck, puck_velocity, line_x)
        target = self._clamp_mallet_target((line_x, crossing_y))
        return self._move_to(mallet, target)

    @staticmethod
    def _predict_lateral_crossing(
        puck: np.ndarray, puck_velocity: np.ndarray, line_x: float
    ) -> float:
        if puck_velocity[0] >= -0.05:
            return float(puck[1])
        time_to_line = float(np.clip((line_x - puck[0]) / puck_velocity[0], 0.0, 1.5))
        return float(puck[1] + puck_velocity[1] * time_to_line)

    def _clear_wall_action(
        self,
        puck: np.ndarray,
        puck_velocity: np.ndarray,
        mallet: np.ndarray,
        *,
        back_wall: bool,
    ) -> np.ndarray:
        lateral_sign = float(np.sign(puck[1]))
        if abs(lateral_sign) < 0.5:
            lateral_sign = 1.0 if puck_velocity[1] >= 0.0 else -1.0
        behind = self._behind_puck_target(
            puck, lateral_offset=lateral_sign * 0.06
        )
        if np.linalg.norm(behind - mallet) > 0.12:
            return self._move_to(mallet, behind)
        lateral_push = 0.35 if back_wall else 0.60
        return self._velocity_action(0.85, -lateral_sign * lateral_push)

    def _behind_puck_target(
        self, puck: np.ndarray, *, lateral_offset: float
    ) -> np.ndarray:
        target = np.asarray(
            (
                puck[0] - MALLET_PUCK_COLLISION_DISTANCE_M - 0.06,
                puck[1] + lateral_offset,
            ),
            dtype=np.float64,
        )
        return self._clamp_mallet_target(target)

    @staticmethod
    def _clamp_mallet_target(target: tuple[float, float] | np.ndarray) -> np.ndarray:
        point = np.asarray(target, dtype=np.float64).reshape(2)
        return np.asarray(
            (
                np.clip(
                    point[0], ROBOT_LENGTH_BOUNDS_M[0], -0.0475
                ),
                np.clip(point[1], ROBOT_WIDTH_BOUNDS_M[0], ROBOT_WIDTH_BOUNDS_M[1]),
            ),
            dtype=np.float64,
        )

    def _move_to(self, current: np.ndarray, target: np.ndarray) -> np.ndarray:
        error = target - current
        long_speed = float(np.clip(error[0] * 4.0, -1.2, 1.4))
        width_speed = float(np.clip(error[1] * 4.0, -1.2, 1.2))
        return self._velocity_action(long_speed, width_speed)

    @staticmethod
    def _velocity_action(long_speed: float, width_speed: float) -> np.ndarray:
        normalized_length_width = velocity_mps_to_action((long_speed, width_speed))
        return normalized_length_width[[1, 0]].copy()
