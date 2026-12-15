"""Rule-based table-state controller used by the Playground prototype."""

from __future__ import annotations

import numpy as np

from core.coordinate_contract import (
    FIELD_LENGTH_M,
    FIELD_WIDTH_M,
    MALLET_PUCK_COLLISION_DISTANCE_M,
    PUCK_RADIUS_M,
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
        self.high_incoming_speed_mps = (
            self.HIGH_INCOMING_SPEED_MPS
            if high_incoming_speed_mps is None
            else float(high_incoming_speed_mps)
        )
        self.low_puck_speed_mps = (
            self.LOW_PUCK_SPEED_MPS
            if low_puck_speed_mps is None
            else float(low_puck_speed_mps)
        )
        self.dwell_threshold_s = (
            self.DWELL_THRESHOLD_S
            if dwell_threshold_s is None
            else float(dwell_threshold_s)
        )
        self.attack_field_length_mm = (
            self.ATTACK_FIELD_LENGTH_MM
            if attack_field_length_mm is None
            else float(attack_field_length_mm)
        )
        self.attack_field_back_offset_mm = (
            self.ATTACK_FIELD_BACK_OFFSET_MM
            if attack_field_back_offset_mm is None
            else float(attack_field_back_offset_mm)
        )
        self.x_minus_wall_depth_mm = (
            self.X_MINUS_WALL_DEPTH_MM
            if x_minus_wall_depth_mm is None
            else float(x_minus_wall_depth_mm)
        )
        self.x_plus_wall_depth_mm = (
            self.X_PLUS_WALL_DEPTH_MM
            if x_plus_wall_depth_mm is None
            else float(x_plus_wall_depth_mm)
        )
        self.back_wall_depth_mm = (
            self.BACK_WALL_DEPTH_MM
            if back_wall_depth_mm is None
            else float(back_wall_depth_mm)
        )
        self.state_name = "STATE_WAIT"
        self.active_zones: tuple[str, ...] = ()
        self.dwell_time_s = 0.0
        self._dwell_zone_key: tuple[str, ...] | None = None
        self._is_shooting = False
        self._incoming_threat = False

    def reset(self) -> None:
        self.state_name = "STATE_WAIT"
        self.active_zones = ()
        self.dwell_time_s = 0.0
        self._dwell_zone_key = None
        self._is_shooting = False
        self._incoming_threat = False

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
        half_length = FIELD_LENGTH_M / 2.0
        defend_line_x = -half_length + 0.22
        hold_line_x = -half_length + 0.35

        zones = self._find_active_zones(puck)
        if zones != self._dwell_zone_key:
            self._dwell_zone_key = zones
            self.dwell_time_s = 0.0
        else:
            self.dwell_time_s += max(0.0, float(dt_s))
        self.active_zones = zones

        # Once the puck has entered the opponent half while moving toward our
        # goal, keep the defensive response active across the center line.
        # Release it only after the puck stops, turns away, or reaches the rear
        # wall where the dedicated wall-clear behavior takes over.
        if puck[0] >= 0.0 and puck_velocity[0] < -0.05:
            self._incoming_threat = True
        elif puck_velocity[0] >= -0.05:
            self._incoming_threat = False

        if "ACHTERWAND" in zones:
            self._is_shooting = False
            self.state_name = "STATE_BACKWALL_CLEAR"
            is_corner = "ZIJWAND X-" in zones or "ZIJWAND X+" in zones
            return self._clear_wall_action(
                puck, puck_velocity, mallet, back_wall=True, is_corner=is_corner
            )

        if "VERDEDIGINGSVELD" in zones:
            self._is_shooting = False
            self.state_name = "STATE_DEFEND_TRACK"
            return self._track_action(puck, puck_velocity, mallet, line_x=defend_line_x)

        if "ZIJWAND X-" in zones or "ZIJWAND X+" in zones:
            self._is_shooting = False
            self.state_name = "STATE_SIDEWALL_PLAY"
            return self._clear_wall_action(
                puck, puck_velocity, mallet, back_wall=False, is_corner=False
            )

        if self._incoming_threat and "ACHTERWAND" not in zones:
            self._is_shooting = False
            self.state_name = "STATE_INTERCEPT"
            intercept_x = min(
                hold_line_x, puck[0] - MALLET_PUCK_COLLISION_DISTANCE_M * 0.5
            )
            return self._track_action(puck, puck_velocity, mallet, line_x=intercept_x)

        if "HOLD_LINE" in zones:
            self._is_shooting = False
            self.state_name = "STATE_HOLD_LINE"
            return self._track_action(puck, puck_velocity, mallet, line_x=hold_line_x)

        if "AANVALSVELD" not in zones:
            self._is_shooting = False
            self.state_name = "STATE_TRACK_ALIGN"
            return self._track_action(puck, puck_velocity, mallet, line_x=defend_line_x)

        if (
            puck_velocity[0] <= -self.high_incoming_speed_mps
            and puck_speed >= self.high_incoming_speed_mps
        ):
            self._is_shooting = False
            self.state_name = "STATE_INTERCEPT"
            intercept_x = min(
                hold_line_x, puck[0] - MALLET_PUCK_COLLISION_DISTANCE_M * 0.5
            )
            return self._track_action(puck, puck_velocity, mallet, line_x=intercept_x)

        if (
            self._is_shooting
            or puck_speed <= self.low_puck_speed_mps
            or self.dwell_time_s >= self.dwell_threshold_s
        ):
            behind = self._behind_puck_target(puck, lateral_offset=0.0)
            if self._is_shooting:
                # Blijf de slag afmaken tot de puck voorbij of uit bereik is
                if (
                    mallet[0] <= puck[0] + 0.03
                    and abs(mallet[1] - puck[1]) < 0.14
                    and puck[0] < -0.05
                ):
                    self.state_name = "STATE_ATTACK_SHOT"
                    return self._shoot_toward_goal(puck, mallet, half_length)
                self._is_shooting = False

            if np.linalg.norm(behind - mallet) > 0.08:
                self.state_name = "STATE_POSITION_BEHIND"
                return self._move_around_puck_to(mallet, puck, behind)

            self._is_shooting = True
            self.state_name = "STATE_ATTACK_SHOT"
            return self._shoot_toward_goal(puck, mallet, half_length)

        self._is_shooting = False
        self.state_name = "STATE_TRACK_ALIGN"
        return self._track_action(puck, puck_velocity, mallet, line_x=defend_line_x)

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
        if puck_velocity[0] >= -0.05 or puck[0] <= line_x:
            return float(puck[1])
        time_to_line = float(np.clip((line_x - puck[0]) / puck_velocity[0], 0.0, 1.5))
        raw_y = float(puck[1] + puck_velocity[1] * time_to_line)
        wall_limit = max(0.05, FIELD_WIDTH_M / 2.0 - PUCK_RADIUS_M)
        # Spiegel zijwandkaatsingen binnen [-wall_limit, +wall_limit]
        span = 2.0 * wall_limit
        shifted = (raw_y + wall_limit) % (2.0 * span)
        if shifted > span:
            shifted = 2.0 * span - shifted
        return float(shifted - wall_limit)

    def _clear_wall_action(
        self,
        puck: np.ndarray,
        puck_velocity: np.ndarray,
        mallet: np.ndarray,
        *,
        back_wall: bool,
        is_corner: bool,
    ) -> np.ndarray:
        lateral_sign = float(np.sign(puck[1]))
        if abs(lateral_sign) < 0.5:
            lateral_sign = 1.0 if puck_velocity[1] >= 0.0 else -1.0

        # Houd aan de binnenkant (weg van de zijwand) zodat de mallet niet klem loopt
        inward_offset = -lateral_sign * (0.04 if is_corner else 0.02)
        behind = self._behind_puck_target(puck, lateral_offset=inward_offset)
        if np.linalg.norm(behind - mallet) > 0.10:
            return self._move_around_puck_to(mallet, puck, behind)

        lateral_push = 0.55 if (back_wall or is_corner) else 0.45
        return self._velocity_action(0.85, -lateral_sign * lateral_push)

    def _shoot_toward_goal(
        self, puck: np.ndarray, mallet: np.ndarray, half_length: float
    ) -> np.ndarray:
        goal_target = np.array([half_length, 0.0], dtype=np.float64)
        shot_dir = goal_target - puck
        norm = float(np.linalg.norm(shot_dir))
        if norm > 1e-6:
            shot_dir /= norm
        else:
            shot_dir = np.array([1.0, 0.0], dtype=np.float64)

        contact_point = puck - shot_dir * (MALLET_PUCK_COLLISION_DISTANCE_M * 0.5)
        aim_vec = contact_point - mallet
        long_speed = 1.0
        width_speed = float(np.clip(aim_vec[1] * 6.0 + shot_dir[1] * 0.6, -0.85, 0.85))
        return self._velocity_action(long_speed, width_speed)

    def _move_around_puck_to(
        self, mallet: np.ndarray, puck: np.ndarray, target: np.ndarray
    ) -> np.ndarray:
        """Ontwijk de puck zijwaarts als de mallet nog vóór de puck staat."""
        clearance = MALLET_PUCK_COLLISION_DISTANCE_M + 0.04
        if mallet[0] > puck[0] - clearance * 0.5 and abs(mallet[1] - puck[1]) < clearance:
            avoid_sign = -1.0 if puck[1] >= 0.0 else 1.0
            detour = self._clamp_mallet_target(
                (mallet[0], puck[1] + avoid_sign * clearance)
            )
            return self._move_to(mallet, detour)
        return self._move_to(mallet, target)

    def _behind_puck_target(
        self, puck: np.ndarray, *, lateral_offset: float
    ) -> np.ndarray:
        target = np.asarray(
            (
                puck[0] - MALLET_PUCK_COLLISION_DISTANCE_M - 0.05,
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
                np.clip(point[0], ROBOT_LENGTH_BOUNDS_M[0], -0.0475),
                np.clip(point[1], ROBOT_WIDTH_BOUNDS_M[0], ROBOT_WIDTH_BOUNDS_M[1]),
            ),
            dtype=np.float64,
        )

    def _move_to(self, current: np.ndarray, target: np.ndarray) -> np.ndarray:
        error = target - current
        long_speed = float(np.clip(error[0] * 4.0, -0.85, 1.0))
        width_speed = float(np.clip(error[1] * 4.0, -0.85, 0.85))
        return self._velocity_action(long_speed, width_speed)

    @staticmethod
    def _velocity_action(long_speed: float, width_speed: float) -> np.ndarray:
        normalized_length_width = velocity_mps_to_action((long_speed, width_speed))
        return normalized_length_width[[1, 0]].copy()
