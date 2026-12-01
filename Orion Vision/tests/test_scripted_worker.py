import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from ai.opponents.attacker import AttackerOpponent
from ai.opponents.defender import DefenderOpponent
from ai.opponents.striker_defender import StrikerDefenderOpponent
from ai.scripted_worker import OPPONENTS, ScriptedOpponentWorker
from core.coordinate_contract import MALLET_RADIUS_M
from core.sim_bridge import SimBridge


class _RecordingOpponent(BaseOpponent):
    received: tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float] | None = None

    def get_action(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        opponent_pos: np.ndarray,
        field_length: float,
        field_width: float,
        mallet_radius: float,
    ) -> np.ndarray:
        type(self).received = (
            puck_pos.copy(),
            puck_vel.copy(),
            opponent_pos.copy(),
            field_length,
            field_width,
            mallet_radius,
        )
        return np.asarray([0.2, 0.3], dtype=np.float64)


def _calibrated_bridge(*, detected: bool = True) -> SimBridge:
    bridge = SimBridge()
    bridge.set_table_corners(
        own_goal_left=(0.0, 0.0),
        own_goal_right=(1000.0, 0.0),
        opponent_goal_right=(1000.0, 800.0),
        opponent_goal_left=(0.0, 800.0),
    )
    bridge.configure_physical_table_bounds()
    bridge.update_from_engine(
        {
            "x": 500.0,
            "y": 400.0,
            "vx": 0.0,
            "vy": 0.0,
            "metadata": {"in_range": detected},
        },
        frame_width=1000,
        frame_height=800,
        frame_rate=20.0,
    )
    bridge.update_telemetry(robot_position=(500.0, 400.0))
    bridge.set_robot_position_mm(0.0, 421.6)
    return bridge


def test_scripted_worker_converts_physical_axes_and_limits_speed(monkeypatch) -> None:
    monkeypatch.setitem(OPPONENTS, "Recording", _RecordingOpponent)
    _RecordingOpponent.received = None
    worker = ScriptedOpponentWorker(
        _calibrated_bridge(),
        "Recording",
    )

    velocity = worker._calculate_action()

    assert velocity == (300.0, -200.0)
    received = _RecordingOpponent.received
    assert received is not None
    puck_pos, puck_vel, mallet_pos, field_length, field_width, mallet_radius = received
    np.testing.assert_allclose(puck_pos, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(puck_vel, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(mallet_pos, [0.5284, 0.0], atol=1e-6)
    assert field_length == 1.94
    assert field_width == 1.02
    assert mallet_radius == MALLET_RADIUS_M
    assert worker._period_ns == 10_000_000


def test_scripted_worker_sees_physical_right_as_positive_puck_width(monkeypatch) -> None:
    monkeypatch.setitem(OPPONENTS, "Recording", _RecordingOpponent)
    _RecordingOpponent.received = None
    bridge = SimBridge()
    bridge.set_table_corners(
        own_goal_left=(22.0, 18.0),
        own_goal_right=(40.0, 205.0),
        opponent_goal_right=(265.0, 220.0),
        opponent_goal_left=(282.0, 33.0),
    )
    bridge.configure_physical_table_bounds()
    bridge.update_from_engine(
        {
            "x": 150.0,
            "y": 190.0,
            "vx": 0.0,
            "vy": 0.0,
            "metadata": {"in_range": True},
        },
        frame_width=300,
        frame_height=240,
        frame_rate=30.0,
    )
    bridge.set_robot_position_mm(0.0, 395.0)
    worker = ScriptedOpponentWorker(bridge, "Recording")

    velocity = worker._calculate_action()

    received = _RecordingOpponent.received
    assert received is not None
    assert received[0][1] > 0.0
    assert velocity[0] > 0.0


def test_scripted_worker_maps_safe_y_limits_into_our_goal_half(monkeypatch) -> None:
    monkeypatch.setitem(OPPONENTS, "Recording", _RecordingOpponent)
    _RecordingOpponent.received = None
    bridge = _calibrated_bridge()
    bridge.set_robot_position_mm(0.0, 0.0)
    worker = ScriptedOpponentWorker(bridge, "Recording")

    worker._calculate_action()

    received = _RecordingOpponent.received
    assert received is not None
    np.testing.assert_allclose(received[2], [0.95, 0.0], atol=1e-6)

    bridge.set_robot_position_mm(0.0, 790.0)
    worker._calculate_action()
    received = _RecordingOpponent.received
    assert received is not None
    np.testing.assert_allclose(received[2], [0.16, 0.0], atol=1e-6)


def test_scripted_worker_maps_forward_velocity_to_positive_plc_y(monkeypatch) -> None:
    class ForwardOpponent(_RecordingOpponent):
        def get_action(self, **kwargs) -> np.ndarray:
            return np.asarray([-0.2, 0.3], dtype=np.float64)

    monkeypatch.setitem(OPPONENTS, "Forward", ForwardOpponent)
    worker = ScriptedOpponentWorker(_calibrated_bridge(), "Forward")

    assert worker._calculate_action() == (300.0, 200.0)


def test_defender_regulator_uses_new_lateral_speed_authority():
    opponent = DefenderOpponent()
    target_length = 1.94 / 2.0 * 0.72

    action = opponent.get_action(
        puck_pos=np.asarray([0.0, 0.1]),
        puck_vel=np.zeros(2),
        opponent_pos=np.asarray([target_length, 0.0]),
        field_length=1.94,
        field_width=1.02,
        mallet_radius=MALLET_RADIUS_M,
    )

    np.testing.assert_allclose(action, [0.0, 1.0])


def test_attacker_regulator_accelerates_toward_target_at_new_speed():
    opponent = AttackerOpponent()

    action = opponent.get_action(
        puck_pos=np.asarray([0.3, 0.2]),
        puck_vel=np.zeros(2),
        opponent_pos=np.asarray([0.2, 0.2]),
        field_length=1.94,
        field_width=1.02,
        mallet_radius=MALLET_RADIUS_M,
    )

    np.testing.assert_allclose(action, [2.0, 0.0])


def test_scripted_worker_allows_forward_velocity_to_1800_mm_s(monkeypatch) -> None:
    class FastOpponent(_RecordingOpponent):
        def get_action(self, **kwargs) -> np.ndarray:
            return np.asarray([-2.5, 0.0], dtype=np.float64)

    monkeypatch.setitem(OPPONENTS, "Fast", FastOpponent)
    worker = ScriptedOpponentWorker(_calibrated_bridge(), "Fast")

    vx_mm_s, vy_mm_s = worker._calculate_action()

    assert vx_mm_s == 0.0
    assert np.isclose(vy_mm_s, 1800.0)


def test_scripted_worker_respects_motor_axis_limit(monkeypatch) -> None:
    class DiagonalOpponent(_RecordingOpponent):
        def get_action(self, **kwargs) -> np.ndarray:
            return np.asarray([2.0, 2.0], dtype=np.float64)

    monkeypatch.setitem(OPPONENTS, "Diagonal", DiagonalOpponent)
    worker = ScriptedOpponentWorker(_calibrated_bridge(), "Diagonal")

    vx_mm_s, vy_mm_s = worker._calculate_action()

    assert (vx_mm_s, vy_mm_s) == (1200.0, -1200.0)
    assert max(abs(vx_mm_s - vy_mm_s), abs(vx_mm_s + vy_mm_s)) == 2400.0


def _striker_worker_with_state(puck_pos, puck_vel, mallet_pos):
    bridge = _calibrated_bridge()
    bridge.get_opponent_physical_state = lambda: (
        np.asarray(puck_pos, dtype=np.float64),
        np.asarray(puck_vel, dtype=np.float64),
        np.asarray(mallet_pos, dtype=np.float64),
    )
    return ScriptedOpponentWorker(bridge, "Striker Defender")


def test_striker_defender_holds_defend_line_and_returns_to_center():
    worker = _striker_worker_with_state(
        puck_pos=(-0.3, 0.25),
        puck_vel=(0.0, 0.0),
        mallet_pos=(0.64, 0.2),
    )

    vx_mm_s, vy_mm_s = worker._calculate_action()

    assert worker.opponent.mode == "DEFEND"
    assert vx_mm_s < 0.0
    assert vy_mm_s == 0.0


def test_striker_defender_predicts_defensive_intercept_with_one_wall_bounce():
    worker = _striker_worker_with_state(
        puck_pos=(0.2, 0.35),
        puck_vel=(1.0, 2.5),
        mallet_pos=(0.64, 0.0),
    )

    vx_mm_s, vy_mm_s = worker._calculate_action()

    assert worker.opponent.mode == "DEFEND"
    assert vx_mm_s == -1500.0
    assert vy_mm_s == 0.0


def test_striker_defender_aligns_behind_puck_before_striking():
    worker = _striker_worker_with_state(
        puck_pos=(0.3, 0.2),
        puck_vel=(0.0, 0.0),
        mallet_pos=(0.1, 0.2),
    )

    vx_mm_s, vy_mm_s = worker._calculate_action()

    assert worker.opponent.mode == "ALIGN"
    assert vy_mm_s < 0.0
    assert vx_mm_s != 0.0


def test_striker_defender_reaches_new_forward_speed_with_acceleration_ramp():
    worker = _striker_worker_with_state(
        puck_pos=(0.3, 0.0),
        puck_vel=(0.0, 0.0),
        mallet_pos=(0.41, 0.0),
    )

    for _ in range(30):
        vx_mm_s, vy_mm_s = worker._calculate_action()

    assert worker.opponent.mode == "STRIKE"
    assert vx_mm_s == 0.0
    assert vy_mm_s == 1800.0


def test_striker_defender_hysteresis_avoids_mode_chatter():
    opponent = StrikerDefenderOpponent()
    args = dict(
        puck_vel=np.asarray([0.0, 0.0]),
        opponent_pos=np.asarray([0.0, 0.0]),
        field_length=1.94,
        field_width=1.02,
        mallet_radius=MALLET_RADIUS_M,
    )

    opponent.get_action(puck_pos=np.asarray([0.3, 0.0]), **args)
    assert opponent.mode == "ALIGN"
    opponent.get_action(puck_pos=np.asarray([0.02, 0.0]), **args)
    assert opponent.mode == "ALIGN"
    opponent.get_action(puck_pos=np.asarray([-0.06, 0.0]), **args)
    assert opponent.mode == "DEFEND"


def test_striker_defender_waits_until_puck_leaves_after_completed_strike():
    opponent = StrikerDefenderOpponent()
    common = dict(
        opponent_pos=np.asarray([0.41, 0.0]),
        field_length=1.94,
        field_width=1.02,
        mallet_radius=MALLET_RADIUS_M,
    )

    strike = opponent.get_action(
        puck_pos=np.asarray([0.3, 0.0]),
        puck_vel=np.asarray([0.0, 0.0]),
        **common,
    )
    np.testing.assert_allclose(strike, [-1.0, 0.0])
    assert opponent.mode == "STRIKE"

    opponent.get_action(
        puck_pos=np.asarray([0.3, 0.0]),
        puck_vel=np.asarray([-0.4, 0.0]),
        **common,
    )
    assert opponent.mode == "DEFEND"
    assert opponent._attack_blocked

    opponent.get_action(
        puck_pos=np.asarray([0.3, 0.0]),
        puck_vel=np.asarray([0.0, 0.0]),
        **common,
    )
    assert opponent.mode == "DEFEND"
    opponent.get_action(
        puck_pos=np.asarray([-0.06, 0.0]),
        puck_vel=np.asarray([0.0, 0.0]),
        **common,
    )
    assert not opponent._attack_blocked


def test_opponent_physical_state_uses_full_table_and_plc_robot_coordinates() -> None:
    bridge = _calibrated_bridge()
    observation_before = bridge.get_observation_vector()

    physical_state = bridge.get_opponent_physical_state()

    assert physical_state is not None
    puck_pos, puck_vel, robot_pos = physical_state
    np.testing.assert_array_equal(bridge.get_observation_vector(), observation_before)
    np.testing.assert_allclose(puck_pos, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(puck_vel, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(robot_pos, [0.5284, 0.0], atol=1e-6)


def test_opponent_physical_state_maps_full_table_and_forward_velocity() -> None:
    bridge = _calibrated_bridge()
    bridge.update_from_engine(
        {
            "x": 500.0,
            "y": 400.0,
            "vx": 0.0,
            "vy": -1.0,
            "metadata": {"in_range": True},
        },
        frame_width=1000,
        frame_height=800,
        frame_rate=20.0,
    )

    physical_state = bridge.get_opponent_physical_state()

    assert physical_state is not None
    puck_pos, puck_vel, _ = physical_state
    assert puck_vel[0] > 0.0
    top_left = bridge.update_from_engine(
        {
            "x": 0.0,
            "y": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "metadata": {"in_range": True},
        },
        frame_width=1000,
        frame_height=800,
        frame_rate=20.0,
    )
    assert top_left is not None
    top_left_state = bridge.get_opponent_physical_state()
    assert top_left_state is not None
    np.testing.assert_allclose(top_left_state[0], [0.97, -0.51], atol=1e-5)
    bottom_right = bridge.update_from_engine(
        {
            "x": 1000.0,
            "y": 800.0,
            "vx": 0.0,
            "vy": 0.0,
            "metadata": {"in_range": True},
        },
        frame_width=1000,
        frame_height=800,
        frame_rate=20.0,
    )
    assert bottom_right is not None
    bottom_right_state = bridge.get_opponent_physical_state()
    assert bottom_right_state is not None
    np.testing.assert_allclose(bottom_right_state[0], [-0.97, 0.51], atol=1e-5)


def test_scripted_worker_outputs_zero_when_puck_is_not_detected() -> None:
    worker = ScriptedOpponentWorker(_calibrated_bridge(detected=False), "Defender")

    assert worker._calculate_action() == (0.0, 0.0)


def test_scripted_worker_outputs_zero_for_stale_puck_detection(monkeypatch) -> None:
    bridge = _calibrated_bridge()
    worker = ScriptedOpponentWorker(bridge, "Defender")
    assert bridge._last_puck_update is not None
    stale_time = bridge._last_puck_update + 1.0
    monkeypatch.setattr("core.sim_bridge.time.monotonic", lambda: stale_time)

    assert worker._calculate_action() == (0.0, 0.0)


def test_physical_calibration_maps_full_table_and_normalizes_plc_robot_separately() -> None:
    bridge = _calibrated_bridge()
    bridge.set_robot_position_mm(0.0, -20.0)
    observation = bridge.get_observation_vector()

    assert bridge.physical_table_calibrated
    assert bridge.table_x_min == -510.0
    assert bridge.table_x_max == 510.0
    assert bridge.table_y_min == -970.0
    assert bridge.table_y_max == 970.0
    np.testing.assert_allclose(observation[6:8], [0.0, -1.0], atol=1e-6)

    top_left = bridge.update_from_engine(
        {
            "x": 0.0,
            "y": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "metadata": {"in_range": True},
        },
        frame_width=1000,
        frame_height=800,
        frame_rate=20.0,
    )
    assert top_left is not None
    np.testing.assert_allclose(top_left[:2], [-1.0, -1.0], atol=1e-6)
