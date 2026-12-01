from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PyQt5.QtWidgets import QApplication

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.gige_worker import GigECameraWorker
from core.live_worker import LiveCameraWorker
from ui.live_dashboard import OrionLiveDashboard


@pytest.fixture
def dashboard(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        LiveCameraWorker,
        "get_available_cameras",
        staticmethod(lambda: []),
    )
    monkeypatch.setattr(
        GigECameraWorker,
        "get_available_gige_cameras",
        staticmethod(lambda: []),
    )
    window = OrionLiveDashboard()
    yield window
    window._motion_safety_timer.stop()
    window.close()
    app.processEvents()


def _set_ready_devices(
    window,
    *,
    state: int,
    detection: bool = True,
    camera_running: bool = True,
):
    worker = SimpleNamespace(
        accepting_commands=True,
        set_motion_enabled=Mock(),
        set_target_velocity=Mock(),
    )
    bridge = SimpleNamespace(
        physical_table_calibrated=True,
        has_fresh_puck_detection=Mock(return_value=detection),
        guard_plc_velocity_mm_s=lambda vx, vy: (vx, vy),
    )
    camera = SimpleNamespace(
        isRunning=lambda: camera_running,
        sim_bridge=bridge,
    )
    window._opcua_connected = True
    window.opcua_worker = worker
    window.live_worker = camera
    window._on_plc_status_updated(True, False, False, "Ready", state)
    return worker, bridge, camera


def test_agent_and_opponent_selector_remains_available_before_tracking(
    dashboard,
) -> None:
    dashboard._on_plc_status_updated(True, False, False, "Ready", 30)

    assert dashboard.combo_controller.isEnabled()
    dashboard.combo_controller.setCurrentText("Defender")
    assert dashboard.combo_controller.currentText() == "Defender"


@pytest.mark.parametrize(("state", "ready"), [(30, True), (40, True), (25, False)])
def test_motion_enable_requires_allowed_ready_tracking_state(
    dashboard, state: int, ready: bool
) -> None:
    _worker, _bridge, _camera = _set_ready_devices(
        dashboard,
        state=state,
        detection=False,
        camera_running=False,
    )

    assert dashboard.btn_enable_robot_motion.isEnabled() is ready


def test_motion_toggle_stays_enabled_and_sends_zero_on_detection_loss(
    dashboard,
) -> None:
    worker, bridge, _camera = _set_ready_devices(dashboard, state=30)
    dashboard._latest_action_mm_s = (100.0, 50.0)

    dashboard.btn_enable_robot_motion.setChecked(True)
    assert worker.set_motion_enabled.call_args_list == [((True,),)]
    assert dashboard._robot_motion_enabled

    bridge.has_fresh_puck_detection.return_value = False
    dashboard._check_robot_motion_safety()

    worker.set_motion_enabled.assert_called_once_with(True)
    worker.set_target_velocity.assert_called_with(0.0, 0.0)
    assert dashboard._robot_motion_enabled
    assert dashboard.btn_enable_robot_motion.isChecked()


def test_camera_stop_keeps_motion_enabled_and_sends_zero(dashboard) -> None:
    worker, _bridge, camera = _set_ready_devices(dashboard, state=30)
    dashboard._latest_action_mm_s = (100.0, 50.0)
    dashboard.btn_enable_robot_motion.setChecked(True)

    camera.isRunning = lambda: False
    dashboard._check_robot_motion_safety()

    worker.set_motion_enabled.assert_called_once_with(True)
    worker.set_target_velocity.assert_called_with(0.0, 0.0)
    assert dashboard.btn_enable_robot_motion.isChecked()


def test_leaving_ready_tracking_states_disables_robot_motion(dashboard) -> None:
    worker, _bridge, _camera = _set_ready_devices(dashboard, state=30)
    dashboard.btn_enable_robot_motion.setChecked(True)

    dashboard._on_plc_status_updated(True, False, False, "Centering", 25)

    assert worker.set_motion_enabled.call_args_list == [
        ((True,),),
        ((False,),),
    ]
    assert not dashboard.btn_enable_robot_motion.isChecked()


def test_action_sink_only_forwards_velocity_when_motion_is_enabled(dashboard) -> None:
    worker, bridge, _camera = _set_ready_devices(dashboard, state=40)
    sink = dashboard._make_action_sink(dashboard._controller_generation)

    sink(120.0, 340.0)
    worker.set_target_velocity.assert_not_called()

    dashboard.btn_enable_robot_motion.setChecked(True)
    sink(120.0, 340.0)

    worker.set_target_velocity.assert_called_once_with(120.0, 340.0)

    bridge.has_fresh_puck_detection.return_value = False
    sink(200.0, 100.0)

    assert worker.set_target_velocity.call_args_list == [
        ((120.0, 340.0),),
        ((0.0, 0.0),),
    ]
    assert dashboard.btn_enable_robot_motion.isChecked()
