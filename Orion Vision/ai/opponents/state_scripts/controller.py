"""Route table situations to independent BaseOpponent state scripts."""

from __future__ import annotations

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from .attack_shot import AttackShotStateOpponent, RicochetShotStateOpponent
from .backwall import BackwallStateOpponent
from .defend import DefendStateOpponent, HoldLineStateOpponent
from .intercept import InterceptStateOpponent
from .position_behind import PositionBehindStateOpponent
from .sidewall import SidewallStateOpponent


class StateScriptOpponent(BaseOpponent):
    """Choose a state and delegate the movement to that state's opponent."""

    HIGH_INCOMING_SPEED_MPS = 0.8
    LOW_PUCK_SPEED_MPS = 0.25
    MAX_PUCK_SPEED_FOR_DWELL_ATTACK_MPS = 0.60
    DWELL_THRESHOLD_S = 0.35
    DEFENSE_RELEASE_DWELL_S = 0.15
    WALL_DEPTH_M = 0.10
    ATTACK_BACK_OFFSET_M = 0.10
    ATTACK_LENGTH_M = 0.65
    CONTROL_DT_S = 0.01

    def __init__(self) -> None:
        self.scripts: dict[str, BaseOpponent] = {
            "STATE_DEFEND_TRACK": DefendStateOpponent(),
            "STATE_HOLD_LINE": HoldLineStateOpponent(),
            "STATE_INTERCEPT": InterceptStateOpponent(),
            "STATE_POSITION_BEHIND": PositionBehindStateOpponent(),
            "STATE_ATTACK_SHOT": RicochetShotStateOpponent(),
            "STATE_SIDEWALL_PLAY": SidewallStateOpponent(),
            "STATE_BACKWALL_CLEAR": BackwallStateOpponent(),
        }
        self.state_name = "STATE_WAIT"
        self.active_zones: tuple[str, ...] = ()
        self.dwell_time_s = 0.0
        self._dwell_zone_key: tuple[str, ...] | None = None
        self._incoming_threat = False
        self._incoming_clear_time_s = 0.0
        self._is_shooting = False
        self.active_script_name = "—"

    def reset(self) -> None:
        self.state_name = "STATE_WAIT"
        self.active_zones = ()
        self.dwell_time_s = 0.0
        self._dwell_zone_key = None
        self._incoming_threat = False
        self._incoming_clear_time_s = 0.0
        self._is_shooting = False
        self.active_script_name = "—"

    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        puck = np.asarray(puck_pos, dtype=np.float64).reshape(2)
        velocity = np.asarray(puck_vel, dtype=np.float64).reshape(2)
        mallet = np.asarray(opponent_pos, dtype=np.float64).reshape(2)
        zones = self._find_zones(puck, field_length, field_width)
        if zones != self._dwell_zone_key:
            self._dwell_zone_key = zones
            self.dwell_time_s = 0.0
        else:
            self.dwell_time_s += self.CONTROL_DT_S
        self.active_zones = zones

        if (
            ("VERDEDIGINGSVELD" in zones or "AANVALSVELD" in zones)
            and velocity[0] < -0.05
        ):
            self._incoming_threat = True
            self._incoming_clear_time_s = 0.0
        elif self._incoming_threat:
            if velocity[0] >= -0.05:
                self._incoming_clear_time_s += self.CONTROL_DT_S
                if self._incoming_clear_time_s >= self.DEFENSE_RELEASE_DWELL_S:
                    self._incoming_threat = False
                    self._incoming_clear_time_s = 0.0
            else:
                self._incoming_clear_time_s = 0.0

        if "ACHTERWAND" in zones:
            return self._run("STATE_BACKWALL_CLEAR", puck, velocity, mallet, field_length, field_width, mallet_radius)
        if "VERDEDIGINGSVELD" in zones:
            return self._run("STATE_DEFEND_TRACK", puck, velocity, mallet, field_length, field_width, mallet_radius)
        if "ZIJWAND X-" in zones or "ZIJWAND X+" in zones:
            return self._run("STATE_SIDEWALL_PLAY", puck, velocity, mallet, field_length, field_width, mallet_radius)
        if self._incoming_threat:
            return self._run("STATE_INTERCEPT", puck, velocity, mallet, field_length, field_width, mallet_radius)
        if "HOLD_LINE" in zones:
            return self._run("STATE_HOLD_LINE", puck, velocity, mallet, field_length, field_width, mallet_radius)

        speed = float(np.linalg.norm(velocity))
        attack_ready = (
            self._is_shooting
            or speed <= self.LOW_PUCK_SPEED_MPS
            or (
                self.dwell_time_s >= self.DWELL_THRESHOLD_S
                and speed <= self.MAX_PUCK_SPEED_FOR_DWELL_ATTACK_MPS
            )
        )
        if attack_ready:
            behind = puck.copy()
            behind[0] -= 0.14
            behind[0] = np.clip(behind[0], -field_length / 2.0, 0.0)
            if self._is_shooting and mallet[0] <= puck[0] + 0.03 and abs(mallet[1] - puck[1]) < 0.14:
                self.state_name = "STATE_ATTACK_SHOT"
                return self._run("STATE_ATTACK_SHOT", puck, velocity, mallet, field_length, field_width, mallet_radius)
            if np.linalg.norm(behind - mallet) > 0.08:
                self._is_shooting = False
                return self._run("STATE_POSITION_BEHIND", puck, velocity, mallet, field_length, field_width, mallet_radius)
            self._is_shooting = True
            return self._run("STATE_ATTACK_SHOT", puck, velocity, mallet, field_length, field_width, mallet_radius)

        self._is_shooting = False
        return self._run("STATE_DEFEND_TRACK", puck, velocity, mallet, field_length, field_width, mallet_radius)

    def _run(self, state: str, puck: np.ndarray, velocity: np.ndarray, mallet: np.ndarray,
             field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        self.state_name = state
        script = self.scripts[state]
        self.active_script_name = type(script).__name__
        return script.get_action(
            puck, velocity, mallet, field_length, field_width, mallet_radius
        )

    def _find_zones(self, puck: np.ndarray, field_length: float, field_width: float) -> tuple[str, ...]:
        half_length = float(field_length) / 2.0
        half_width = float(field_width) / 2.0
        attack_start = -half_length + self.ATTACK_BACK_OFFSET_M
        attack_end = attack_start + self.ATTACK_LENGTH_M
        zones: list[str] = []
        if puck[0] >= 0.0:
            return ("VERDEDIGINGSVELD",)
        if puck[0] <= -half_length + self.WALL_DEPTH_M:
            zones.append("ACHTERWAND")
        elif attack_start <= puck[0] < attack_end:
            zones.append("AANVALSVELD")
        else:
            zones.append("HOLD_LINE")
        if puck[1] <= -half_width + self.WALL_DEPTH_M:
            zones.append("ZIJWAND X-")
        if puck[1] >= half_width - self.WALL_DEPTH_M:
            zones.append("ZIJWAND X+")
        return tuple(zones)
