"""Background worker for the live rule-based opponent controllers."""

from __future__ import annotations

import time
import threading
from collections.abc import Callable

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from ai.opponents.attacker import AttackerOpponent, ComplexOpponent
from ai.opponents.basic import BasicHit
from ai.opponents.base_opponent import BaseOpponent
from ai.opponents.corner import CornerAwareStrikerOpponent
from ai.opponents.defender import DefenderOpponent
from ai.opponents.experimentel import ReceiveStrikerOpponent
from ai.opponents.modular import (
    CornerClearOpponent,
    DefendOpponent,
    ModularOpponent,
    ReceiveOpponent,
    StrikeOpponent,
)
from ai.opponents.striker_defender import SimpleStrikerOpponent
from ai.opponents.state_scripts import LiveStateScriptOpponent
from core.coordinate_contract import MALLET_RADIUS_M
from core.opcua_worker import limit_velocity
from core.sim_bridge import SimBridge

ActionSink = Callable[[float, float], None]

OPPONENTS: dict[str, type[BaseOpponent]] = {
    "Basic Hit": BasicHit,
    "Complex Opponent": ComplexOpponent,
    "Attacker": AttackerOpponent,
    "Defender": DefenderOpponent,
    "Striker Defender": SimpleStrikerOpponent,
    "Corner Opponent": CornerAwareStrikerOpponent,
    "Experimental": ReceiveStrikerOpponent,
    "Modular Opponent": ModularOpponent,
    "Defend Opponent": DefendOpponent,
    "Receive Opponent": ReceiveOpponent,
    "Corner Clear Opponent": CornerClearOpponent,
    "Strike Opponent": StrikeOpponent,
    "State Script Opponent": LiveStateScriptOpponent,
}


class ScriptedOpponentWorker(QThread):
    """Run a scripted opponent against the newest calibrated live observation."""

    action_updated = pyqtSignal(float, float)
    state_updated = pyqtSignal(str, str, str, object, float, str)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        sim_bridge: SimBridge,
        opponent_name: str,
        action_sink: ActionSink | None = None,
        frequency_hz: float = 100.0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if opponent_name not in OPPONENTS:
            raise ValueError(f"Unknown scripted opponent: {opponent_name}")
        if frequency_hz <= 0.0:
            raise ValueError("frequency_hz must be greater than zero")
        self.sim_bridge = sim_bridge
        if opponent_name == "Complex Opponent":
            self.opponent: BaseOpponent = ComplexOpponent(
                max_speed=2.4,
                kp_scale=1.0,
                min_x_ratio=0.25,
                strike_px_min=0.28,
                strike_vx_threshold=-0.25,
            )
        else:
            self.opponent = OPPONENTS[opponent_name]()
        self.opponent_name = opponent_name
        self._action_sink = action_sink
        self._period_ns = int(1_000_000_000 / frequency_hz)
        self._stop_requested = threading.Event()
        self._has_live_state = False
        self._last_live_detection_ns: int | None = None
        self._last_state_payload: tuple[str, str, tuple[str, ...], float] | None = None
        self._last_state_signature: tuple[str, str, str, tuple[str, ...], str] | None = None
        self._last_state_emit_ns = 0

    def stop(self) -> None:
        self._stop_requested.set()

    def run(self) -> None:
        deadline_ns = time.perf_counter_ns()
        try:
            while not self._stop_requested.is_set():
                action = self._calculate_action()
                if self._action_sink is not None:
                    self._action_sink(*action)
                self.action_updated.emit(*action)
                self._emit_state_status()

                deadline_ns += self._period_ns
                remaining_ns = deadline_ns - time.perf_counter_ns()
                if remaining_ns > 0:
                    self.usleep(max(1, int(remaining_ns / 1_000)))
                elif -remaining_ns >= self._period_ns:
                    deadline_ns = time.perf_counter_ns()
        except Exception as exc:
            self.error_occurred.emit(
                f"{self.opponent_name} controller stopped: {exc}"
            )
            if self._action_sink is not None:
                try:
                    self._action_sink(0.0, 0.0)
                except Exception as stop_exc:
                    self.error_occurred.emit(
                        f"{self.opponent_name} safe-stop enqueue failed: {stop_exc}"
                    )
            self.action_updated.emit(0.0, 0.0)
        finally:
            self._stop_requested.set()

    def _calculate_action(self) -> tuple[float, float]:
        self._has_live_state = False
        if (
            not self.sim_bridge.physical_table_calibrated
            or not self.sim_bridge.has_fresh_puck_detection(max_age_s=0.25)
        ):
            return 0.0, 0.0

        physical_state = self.sim_bridge.get_opponent_physical_state()
        if physical_state is None:
            return 0.0, 0.0
        self._has_live_state = True
        self._last_live_detection_ns = time.perf_counter_ns()
        puck_pos_m, puck_vel_mps, mallet_pos_m = physical_state
        field_length_mm = SimBridge.PHYSICAL_TABLE_LENGTH_MM
        field_width_mm = SimBridge.PHYSICAL_TABLE_WIDTH_MM

        desired_velocity_mps = np.asarray(
            self.opponent.get_action(
                puck_pos=puck_pos_m,
                puck_vel=puck_vel_mps,
                opponent_pos=mallet_pos_m,
                field_length=field_length_mm / 1000.0,
                field_width=field_width_mm / 1000.0,
                mallet_radius=MALLET_RADIUS_M,
            ),
            dtype=np.float64,
        ).reshape(-1)
        if desired_velocity_mps.shape != (2,) or not np.isfinite(desired_velocity_mps).all():
            raise ValueError("Opponent must return a finite 2D velocity in m/s")

        # Policies use positive depth toward our goal; PLC Y points forward.
        vx_mm_s = float(desired_velocity_mps[1] * 1000.0)
        vy_mm_s = float(-desired_velocity_mps[0] * 1000.0)
        return limit_velocity(vx_mm_s, vy_mm_s)

    def _emit_state_status(self) -> None:
        now_ns = time.perf_counter_ns()
        if self._has_live_state:
            state = getattr(self.opponent, "state_name", None)
            if state is None:
                state = getattr(self.opponent, "state", None)
            if state is None:
                state = getattr(self.opponent, "mode", "ACTIEF")
            state_name = getattr(state, "name", str(state))
            zones = tuple(getattr(self.opponent, "active_zones", ()))
            dwell_time_s = float(getattr(self.opponent, "dwell_time_s", 0.0))
            script_name = getattr(
                self.opponent,
                "active_script_name",
                type(self.opponent).__name__,
            )
            self._last_state_payload = (
                state_name,
                str(script_name),
                zones,
                dwell_time_s,
            )
        elif self._last_state_payload is not None:
            state_name, script_name, zones, dwell_time_s = self._last_state_payload
        else:
            state_name = "Wachten op live puckdata"
            script_name = type(self.opponent).__name__
            zones = ()
            dwell_time_s = 0.0

        if self._has_live_state or self._last_live_detection_ns is None:
            detection_status = "Puck gedetecteerd" if self._has_live_state else "Wachten op puckdetectie"
        elif now_ns - self._last_live_detection_ns < 500_000_000:
            # Brief detector gaps should not make the state badge flicker.
            detection_status = "Puck gedetecteerd"
        else:
            detection_status = "Puck niet zichtbaar; laatste state vastgehouden"

        signature = (
            self.opponent_name,
            state_name,
            script_name,
            zones,
            detection_status,
        )
        if (
            signature != self._last_state_signature
            or now_ns - self._last_state_emit_ns >= 100_000_000
        ):
            self.state_updated.emit(
                self.opponent_name,
                state_name,
                script_name,
                zones,
                dwell_time_s,
                detection_status,
            )
            self._last_state_signature = signature
            self._last_state_emit_ns = now_ns
