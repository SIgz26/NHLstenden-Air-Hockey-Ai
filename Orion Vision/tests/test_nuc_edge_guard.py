import numpy as np

from ai.air_hockey_env import AirHockeyGymEnv
from core.coordinate_contract import (
    NUC_X_BOUNDS_MM,
    NUC_Y_BOUNDS_MM,
    NUC_EDGE_DECEL_MPS2,
    PLC_X_BOUNDS_MM,
    PLC_X_PHYSICAL_BOUNDS_MM,
    PLC_Y_BOUNDS_MM,
    PLC_Y_PHYSICAL_BOUNDS_MM,
    MALLET_FORWARD_MAX_SPEED_MPS,
    MALLET_LATERAL_MAX_SPEED_MPS,
    MALLET_MAX_ACCELERATION_MPS2,
    MALLET_REVERSE_MAX_SPEED_MPS,
    MOTOR_MAX_SPEED_MPS,
    ROBOT_LENGTH_BOUNDS_M,
    ROBOT_WIDTH_BOUNDS_M,
    action_to_plc_velocity_mm_s,
    apply_nuc_edge_guard,
    limit_plc_velocity_mps,
)
from core.sim_bridge import SimBridge


def test_edge_guard_passes_full_speed_outside_braking_region():
    position = np.asarray(
        [sum(ROBOT_LENGTH_BOUNDS_M) / 2.0, sum(ROBOT_WIDTH_BOUNDS_M) / 2.0]
    )
    target = np.asarray([0.8, -0.6])

    guarded = apply_nuc_edge_guard(position, np.zeros(2), target)

    np.testing.assert_allclose(guarded, target)


def test_edge_guard_brakes_proportionally_and_stops_at_exact_boundary():
    low, high = ROBOT_LENGTH_BOUNDS_M
    width_mid = sum(ROBOT_WIDTH_BOUNDS_M) / 2.0
    target = np.asarray([0.8, 0.4])

    near_edge = apply_nuc_edge_guard(
        np.asarray([high - 0.01, width_mid]), np.zeros(2), target
    )
    assert 0.0 < near_edge[0] < target[0]
    assert np.isclose(near_edge[1] / near_edge[0], target[1] / target[0])

    at_edge = apply_nuc_edge_guard(
        np.asarray([high, width_mid]), np.zeros(2), target
    )
    assert at_edge[0] == 0.0
    assert at_edge[1] == 0.0

    # Motion away from the same edge remains unrestricted.
    away = apply_nuc_edge_guard(
        np.asarray([high, width_mid]), np.zeros(2), np.asarray([-0.7, 0.2])
    )
    np.testing.assert_allclose(away, [-0.7, 0.2])

    # A small excursion is corrected smoothly back toward the workspace.
    outside = apply_nuc_edge_guard(
        np.asarray([high + 0.01, width_mid]), np.zeros(2), target
    )
    assert outside[0] < 0.0


def test_sim_bridge_and_environment_share_active_workspace():
    assert SimBridge.NUC_X_BOUNDS_MM == NUC_X_BOUNDS_MM
    assert SimBridge.NUC_Y_BOUNDS_MM == NUC_Y_BOUNDS_MM
    assert AirHockeyGymEnv.ROBOT_LENGTH_BOUNDS_M == ROBOT_LENGTH_BOUNDS_M
    assert AirHockeyGymEnv.ROBOT_WIDTH_BOUNDS_M == ROBOT_WIDTH_BOUNDS_M


def test_plc_and_nuc_bounds_match_the_physical_coordinate_contract():
    assert PLC_X_PHYSICAL_BOUNDS_MM == (-462.5, 462.5)
    assert PLC_Y_PHYSICAL_BOUNDS_MM == (-20.0, 810.0)
    assert PLC_X_BOUNDS_MM == (-442.5, 442.5)
    assert PLC_Y_BOUNDS_MM == (0.0, 790.0)
    assert NUC_X_BOUNDS_MM == (-440.5, 440.5)
    assert NUC_Y_BOUNDS_MM == (2.0, 788.0)
    assert NUC_EDGE_DECEL_MPS2 == 8.0
    assert MALLET_FORWARD_MAX_SPEED_MPS == 1.8
    assert MALLET_REVERSE_MAX_SPEED_MPS == 1.5
    assert MALLET_LATERAL_MAX_SPEED_MPS == 1.5
    assert MOTOR_MAX_SPEED_MPS == 2.4
    assert MALLET_MAX_ACCELERATION_MPS2 == 7.0


def test_positive_ai_length_is_positive_plc_y_and_obeys_asymmetric_limits():
    assert action_to_plc_velocity_mm_s((1.0, 0.0)) == (0.0, 1800.0)
    assert action_to_plc_velocity_mm_s((-1.0, 0.0)) == (0.0, -1500.0)
    assert action_to_plc_velocity_mm_s((0.0, 1.0)) == (1500.0, 0.0)
    assert limit_plc_velocity_mps(0.0, 1.8) == (0.0, 1.8)
    assert limit_plc_velocity_mps(0.0, -1.8) == (0.0, -1.5)
    assert limit_plc_velocity_mps(1.5, 1.5) == (1.2, 1.2)


def test_bridge_does_not_brake_positive_plc_y_at_the_rear_nuc_edge():
    bridge = SimBridge()
    bridge.set_robot_position_mm(0.0, NUC_Y_BOUNDS_MM[0])

    assert bridge.guard_plc_velocity_mm_s(0.0, 100.0) == (0.0, 100.0)
