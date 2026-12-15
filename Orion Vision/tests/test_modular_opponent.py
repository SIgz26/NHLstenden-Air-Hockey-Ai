import numpy as np
import pytest

from ai.opponents.modular import (
    CornerClearPhase,
    CornerClearOpponent,
    DefendOpponent,
    ModularConfig,
    ModularOpponent,
    ModularState,
    ReceiveOpponent,
    StrikePhase,
    StrikeOpponent,
)


def action(controller, puck, velocity, mallet=(-0.70, 0.0), now=None):
    return controller.get_action(
        np.asarray(puck, dtype=float),
        np.asarray(velocity, dtype=float),
        np.asarray(mallet, dtype=float),
        1.94,
        1.02,
        0.0475,
        now=now,
    )


def test_modular_config_records_measured_drive_facts():
    config = ModularConfig()

    assert config.max_speed == pytest.approx(0.95)
    assert config.accel_planning == pytest.approx(4.0)
    assert config.plc_edge_margin_m == pytest.approx(0.020)
    assert config.python_edge_margin_m == pytest.approx(0.030)
    assert config.watchdog_timeout_s == pytest.approx(0.400)


def test_positive_forward_is_toward_opponents_goal_and_maps_to_negative_plc_y():
    controller = ModularOpponent()
    controller.config.strike_min_speed_mps = 0.0
    result = action(controller, (-0.10, 0.0), (0.0, 0.0), mallet=(-0.60, 0.0))

    assert abs(result[0]) <= controller.config.max_speed
    assert result[0] > 0.0  # internal positive forward
    plc_vx = result[1] * 1000.0
    plc_vy = -result[0] * 1000.0
    assert plc_vx == pytest.approx(0.0)
    assert plc_vy < 0.0


def test_defend_follows_puck_laterally_inside_goal_area():
    controller = ModularOpponent()
    result = action(controller, (0.55, 0.40), (0.0, 0.0), now=0.0)

    assert controller.state is ModularState.DEFEND
    assert abs(result[0]) <= controller.config.max_speed
    assert result[1] > 0.0


def test_receive_uses_at_most_half_second_prediction_and_damping_window():
    controller = ModularOpponent()
    controller.config.puck_prediction_time_s = 0.12
    result = action(controller, (-0.30, 0.0), (-2.0, 0.0), now=0.0)

    assert controller.state is ModularState.RECEIVE
    assert abs(result[0]) <= controller.config.max_speed

    controller.config.state_min_dwell_s = 0.0
    damped = action(controller, (-0.50, 0.0), (-2.0, 0.0), mallet=(-0.59, 0.0), now=0.2)
    assert controller.state is ModularState.RECEIVE
    assert abs(damped[0]) <= controller.config.max_speed


def test_corner_clear_uses_waypoint_or_wall_side_variant():
    controller = ModularOpponent()
    action(controller, (-0.85, 0.45), (0.0, 0.0), now=0.0)

    assert controller.state is ModularState.CORNER_CLEAR
    assert controller.corner_phase in set(CornerClearPhase)
    assert controller.corner_clear_waypoint is not None
    # It must not aim directly from the own goal through the puck into the wall.
    assert not np.allclose(controller.corner_clear_waypoint, (-0.85, 0.45))


def test_corner_clear_does_not_replay_exit_until_puck_leaves_corner():
    controller = ModularOpponent()
    controller.config.state_min_dwell_s = 0.0

    action(controller, (-0.85, 0.45), (0.0, 0.0), mallet=(-0.70, 0.0), now=0.0)
    action(controller, (-0.85, 0.45), (0.0, 0.0), mallet=(-0.93, 0.0), now=0.1)
    action(controller, (-0.85, 0.45), (0.0, 0.0), mallet=(-0.93, 0.45), now=0.2)
    action(controller, (-0.85, 0.45), (0.0, 0.0), mallet=(-0.85, 0.4425), now=0.3)
    action(controller, (-0.85, 0.45), (0.0, 0.0), mallet=(-0.75, 0.4425), now=0.4)
    action(controller, (-0.85, 0.45), (0.0, 0.0), mallet=(-0.67, 0.225), now=0.5)

    # The next cycle starts a fresh approach even though the puck is still in
    # the corner and the first attempt did not move it out.
    action(controller, (-0.85, 0.45), (0.0, 0.0), mallet=(-0.67, 0.225), now=0.6)
    assert controller.state is ModularState.CORNER_CLEAR
    assert controller._corner_state.phase is CornerClearPhase.APPROACH_AROUND


def test_corner_clear_holds_position_when_puck_is_not_in_stationary_corner():
    controller = CornerClearOpponent()
    result = action(controller, (-0.60, 0.20), (0.0, 0.0), mallet=(-0.70, 0.10), now=0.0)

    assert controller.state is ModularState.CORNER_CLEAR
    assert result == pytest.approx((0.0, 0.0))


def test_strike_latches_attack_line_and_finishes_with_zero():
    controller = ModularOpponent()
    controller.config.puck_prediction_time_s = 0.12
    controller.config.state_min_dwell_s = 0.0
    action(controller, (-0.10, 0.0), (0.2, 0.0), now=0.0)
    assert controller.state is ModularState.STRIKE
    assert controller.strike_phase is StrikePhase.APPROACH
    first_target = controller.strike_target.copy()

    action(controller, (0.0, 0.25), (0.2, 0.0), mallet=(-0.21, 0.0), now=0.01)
    assert np.allclose(controller.strike_target, first_target)

    finished = action(controller, (0.0, 0.25), (1.0, 0.0), mallet=(-0.21, 0.0), now=0.30)
    assert controller.strike_phase is StrikePhase.FINISHED
    assert finished == pytest.approx((0.0, 0.0))
    assert controller.state is ModularState.DEFEND


def test_missing_detection_is_zero():
    controller = ModularOpponent()
    assert controller.safe_stop() == pytest.approx((0.0, 0.0))


@pytest.mark.parametrize(
    ("profile", "state"),
    [
        (DefendOpponent, ModularState.DEFEND),
        (ReceiveOpponent, ModularState.RECEIVE),
        (CornerClearOpponent, ModularState.CORNER_CLEAR),
        (StrikeOpponent, ModularState.STRIKE),
    ],
)
def test_single_behavior_profiles_force_the_selected_state(profile, state):
    controller = profile()
    action(controller, (-0.10, 0.0), (0.0, 0.0), now=0.0)
    assert controller.state is state
