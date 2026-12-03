"""100 Hz background inference worker for a live SAC controller."""

from __future__ import annotations

import time
import threading
from collections.abc import Callable

from ai.sac_controller import LiveSACController, check_sac_runtime
from core.coordinate_contract import (
    action_to_plc_velocity_mm_s,
    puck_x_alignment_500_action_to_plc_velocity_mm_s,
    puck_x_alignment_action_to_plc_velocity_mm_s,
    staged_sac_500_action_to_plc_velocity_mm_s,
    staged_sac_action_to_plc_velocity_mm_s,
    xy_action_to_plc_velocity_mm_s,
)
from PyQt5.QtCore import QThread, pyqtSignal

ActionSink = Callable[[float, float], None]


class SACAgentWorker(QThread):
    """Run policy inference on a dedicated thread at a configured rate.

    ``action_sink`` receives the environment-scaled action in mm/s and should
    be a non-blocking enqueue operation for an actuator adapter. Do not perform
    synchronous network I/O in the callback. The normalized prediction is also
    emitted for the GUI and external consumers.
    """

    action_updated = pyqtSignal(float, float)
    error_occurred = pyqtSignal(str)
    def __init__(
        self,
        controller: LiveSACController,
        action_sink: ActionSink | None = None,
        frequency_hz: float = 100.0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if frequency_hz <= 0.0:
            raise ValueError("frequency_hz must be greater than zero")
        self.controller = controller
        self._action_sink = action_sink
        self._period_ns = int(1_000_000_000 / frequency_hz)
        self._stop_requested = threading.Event()
        self.completed_steps = 0
        self.deadline_misses = 0

    def set_action_sink(self, action_sink: ActionSink | None) -> None:
        """Set the non-blocking action consumer used by an actuator adapter."""
        self._action_sink = action_sink

    @classmethod
    def _to_plc_velocity(
        cls, action_length: float, action_width: float
    ) -> tuple[float, float]:
        """Convert a legacy [length,width] policy action to PLC X/Y mm/s."""
        return action_to_plc_velocity_mm_s((action_length, action_width))

    @classmethod
    def _to_plc_xy_velocity(
        cls, action_x: float, action_y: float
    ) -> tuple[float, float]:
        """Convert a physical [X,Y] policy action to PLC X/Y mm/s."""
        return xy_action_to_plc_velocity_mm_s((action_x, action_y))

    @classmethod
    def _to_plc_puck_x_alignment_velocity(
        cls, action_x: float, action_y: float
    ) -> tuple[float, float]:
        """Use the alignment model's low-speed X-only actuator profile."""
        return puck_x_alignment_action_to_plc_velocity_mm_s((action_x, action_y))

    @classmethod
    def _to_plc_puck_x_alignment_500_velocity(
        cls, action_x: float, action_y: float
    ) -> tuple[float, float]:
        """Use the alignment model's 500 mm/s X-only actuator profile."""
        return puck_x_alignment_500_action_to_plc_velocity_mm_s((action_x, action_y))

    @classmethod
    def _to_plc_staged_sac_velocity(
        cls, action_x: float, action_y: float
    ) -> tuple[float, float]:
        """Use the staged curriculum's 200 mm/s per-axis action profile."""
        return staged_sac_action_to_plc_velocity_mm_s((action_x, action_y))

    @classmethod
    def _to_plc_staged_sac_500_velocity(
        cls, action_x: float, action_y: float
    ) -> tuple[float, float]:
        """Use the staged curriculum's 500 mm/s per-axis actuator profile."""
        return staged_sac_500_action_to_plc_velocity_mm_s((action_x, action_y))

    def stop(self) -> None:
        """Request the inference loop to stop after its current iteration."""
        self._stop_requested.set()

    def run(self) -> None:
        if self.controller.model is None:
            try:
                check_sac_runtime()
            except RuntimeError as exc:
                self.error_occurred.emit(str(exc))
                return
            self.error_occurred.emit("No SAC model is loaded")
            return

        deadline_ns = time.perf_counter_ns()
        while not self._stop_requested.is_set():
            try:
                bridge = self.controller.sim_bridge
                if (
                    bridge.physical_table_calibrated
                    and bridge.has_fresh_puck_detection(max_age_s=0.25)
                ):
                    action_length, action_width = self.controller.predict_action()
                else:
                    action_length = action_width = 0.0
                action_sink = self._action_sink
                if action_sink is not None:
                    model_shape = self.controller.model.observation_space.shape
                    if model_shape == (12,):
                        action_profile = getattr(
                            self.controller, "action_profile", "default"
                        )
                        if action_profile == "puck_x_alignment":
                            convert_action = self._to_plc_puck_x_alignment_velocity
                        elif action_profile == "puck_x_alignment_500mm_s":
                            convert_action = self._to_plc_puck_x_alignment_500_velocity
                        elif action_profile == "staged_hockey_200mm_s":
                            convert_action = self._to_plc_staged_sac_velocity
                        elif action_profile == "staged_hockey_500mm_s":
                            convert_action = self._to_plc_staged_sac_500_velocity
                        else:
                            convert_action = self._to_plc_xy_velocity
                    else:
                        convert_action = self._to_plc_velocity
                    action_sink(
                        *convert_action(action_length, action_width)
                    )
                self.action_updated.emit(action_length, action_width)
                self.completed_steps += 1
            except Exception as exc:
                action_sink = self._action_sink
                if action_sink is not None:
                    try:
                        action_sink(0.0, 0.0)
                    except Exception as stop_exc:
                        self.error_occurred.emit(
                            f"SAC safe-stop enqueue failed: {stop_exc}"
                        )
                self.error_occurred.emit(f"SAC inference stopped: {exc}")
                break

            deadline_ns += self._period_ns
            now_ns = time.perf_counter_ns()
            remaining_ns = deadline_ns - now_ns
            if remaining_ns > 0:
                self.usleep(max(1, int(remaining_ns / 1_000)))
            else:
                self.deadline_misses += 1
                if -remaining_ns >= self._period_ns:
                    deadline_ns = now_ns
