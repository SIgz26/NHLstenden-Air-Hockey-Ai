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
from ai.agent_worker import SACAgentWorker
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


def test_modular_opponent_is_available_in_live_controller_selector(dashboard) -> None:
    assert dashboard.combo_controller.findText("Modular Opponent") >= 0
    assert dashboard.combo_controller.findText("Defend Opponent") >= 0
    assert dashboard.combo_controller.findText("Receive Opponent") >= 0
    assert dashboard.combo_controller.findText("Corner Clear Opponent") >= 0
    assert dashboard.combo_controller.findText("Strike Opponent") >= 0
    dashboard.combo_controller.setCurrentText("Modular Opponent")
    assert dashboard.combo_controller.currentText() == "Modular Opponent"


def test_live_stream_uses_red_target_and_less_negative_fisheye_default(dashboard) -> None:
    assert dashboard.fisheye_k1_slider.value() == -200
    dashboard.combo_engine.setCurrentText("HSV Detection")
    assert dashboard.slider_h_min.value() == 0
    assert dashboard.slider_h_max.value() == 16
    assert dashboard.slider_s_min.value() == 154
    assert dashboard.slider_s_max.value() == 218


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

    worker.set_target_velocity.assert_called_once_with(30.0, 85.0)

    bridge.has_fresh_puck_detection.return_value = False
    sink(200.0, 100.0)

    assert worker.set_target_velocity.call_args_list == [
        ((30.0, 85.0),),
        ((0.0, 0.0),),
    ]
    assert dashboard.btn_enable_robot_motion.isChecked()


@pytest.mark.parametrize("scale_percent", [0, 25, 100])
def test_robot_command_scale_applies_once_to_ai_and_scripted_cartesian_commands(
    dashboard, scale_percent: int
) -> None:
    worker, _bridge, _camera = _set_ready_devices(dashboard, state=40)
    dashboard.robot_command_scale_slider.setValue(scale_percent)
    dashboard.btn_enable_robot_motion.setChecked(True)
    sink = dashboard._make_action_sink(dashboard._controller_generation)

    ai_command = SACAgentWorker._to_plc_xy_velocity(0.5, -0.25)
    scripted_command = (120.0, -340.0)
    sink(*ai_command)
    sink(*scripted_command)

    scale = scale_percent / 100.0
    actual_calls = [call.args for call in worker.set_target_velocity.call_args_list]
    expected_calls = [
        (ai_command[0] * scale, ai_command[1] * scale),
        (scripted_command[0] * scale, scripted_command[1] * scale),
    ]
    for actual, expected in zip(actual_calls, expected_calls, strict=True):
        assert actual == pytest.approx(expected)
    assert dashboard.robot_command_scale_slider.isEnabled() is False


def test_robot_command_scale_preserves_signs_and_hbot_limit(dashboard) -> None:
    worker, _bridge, _camera = _set_ready_devices(dashboard, state=40)
    dashboard.robot_command_scale_slider.setValue(100)
    dashboard.btn_enable_robot_motion.setChecked(True)
    sink = dashboard._make_action_sink(dashboard._controller_generation)

    sink(1500.0, -1500.0)

    vx, vy = worker.set_target_velocity.call_args.args
    assert vx == pytest.approx(1200.0)
    assert vy == pytest.approx(-1200.0)
    assert abs(vx) + abs(vy) == pytest.approx(2400.0)


def test_zero_scale_and_motion_disable_keep_zero_commands(dashboard) -> None:
    worker, _bridge, _camera = _set_ready_devices(dashboard, state=40)
    dashboard.robot_command_scale_slider.setValue(0)
    dashboard.btn_enable_robot_motion.setChecked(True)
    sink = dashboard._make_action_sink(dashboard._controller_generation)
    sink(500.0, -700.0)
    assert worker.set_target_velocity.call_args.args == (0.0, 0.0)

    dashboard.btn_enable_robot_motion.setChecked(False)
    assert worker.set_motion_enabled.call_args_list[-1].args == (False,)


def test_opcua_disconnect_disables_motion_and_queues_safe_stop(dashboard) -> None:
    worker, _bridge, _camera = _set_ready_devices(dashboard, state=40)
    dashboard.btn_enable_robot_motion.setChecked(True)
    dashboard._on_opcua_status("Disconnected")

    assert not dashboard._robot_motion_enabled
    assert worker.set_motion_enabled.call_args_list[-1].args == (False,)
