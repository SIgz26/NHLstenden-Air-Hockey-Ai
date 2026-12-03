"""Unit tests for reward shaping, collision accounting, and skill-env balance."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ai.air_hockey_env import AirHockeyGymEnv
from ai.puck_x_alignment_env import PuckXAlignmentEnv
from ai.reward_visual_runner import build_reward_scenarios
from ai.sac_skill_envs import ApproachPuckEnv, DirectedHitEnv, GentleContactEnv
from ai.square_route_env import SquareRouteEnv


def test_tailgating_separating_puck_does_not_award_robot_contact():
    env = AirHockeyGymEnv(seed=1, opponent_type="none")
    env.reset(seed=1)
    env._robot_position[:] = (-0.50, 0.0)
    env._robot_velocity[:] = (0.5, 0.0)
    # Within combined radius, but puck is already moving away faster than robot.
    env._puck_position[:] = (-0.43, 0.0)
    env._puck_velocity[:] = (1.2, 0.0)

    _, reward, _, _, info = env.step(np.asarray([0.0, 0.0], dtype=np.float32))

    assert not info["robot_contact"]
    assert "robot_contact" not in info["reward_components"]
    assert reward < 0.0
    env.close()


def test_backward_hit_toward_own_goal_is_not_positively_rewarded():
    env = AirHockeyGymEnv(seed=2, opponent_type="none")
    env.reset(seed=2)
    env._robot_position[:] = (-0.40, 0.0)
    env._robot_velocity[:] = (-1.2, 0.0)
    env._puck_position[:] = (-0.47, 0.0)
    env._puck_velocity[:] = (0.0, 0.0)

    _, reward, _, _, info = env.step(np.asarray([0.0, -1.0], dtype=np.float32))

    assert info["robot_contact"]
    assert "robot_contact" not in info["reward_components"]
    assert "own_goal_hit_penalty" in info["reward_components"]
    assert reward < 0.0
    env.close()


def test_waiting_stationary_on_alignment_or_home_never_yields_positive_reward():
    for mode in AirHockeyGymEnv.REWARD_MODES:
        env = AirHockeyGymEnv(seed=3, reward_mode=mode, opponent_type="none")
        env.reset(seed=3)

        # Puck on own half, robot aligned in Y and stationary.
        env._robot_position[:] = (-0.60, 0.10)
        env._robot_velocity[:] = (0.0, 0.0)
        env._puck_position[:] = (-0.30, 0.10)
        env._puck_velocity[:] = (0.0, 0.0)
        _, align_reward, _, _, _ = env.step(np.zeros(2, dtype=np.float32))
        assert align_reward < 0.0

        # Puck on opponent half, robot parked at home_x and stationary.
        env._robot_position[:] = (-env.FIELD_LENGTH_M / 2.0 * 0.70, 0.0)
        env._robot_velocity[:] = (0.0, 0.0)
        env._puck_position[:] = (0.40, 0.0)
        env._puck_velocity[:] = (0.0, 0.0)
        _, home_reward, _, _, _ = env.step(np.zeros(2, dtype=np.float32))
        assert home_reward < 0.0
        env.close()


def test_reward_modes_are_monotonically_differentiated():
    profiles = AirHockeyGymEnv.REWARD_PROFILES
    assert profiles["aggressive"]["defensive_alignment"] < profiles["balanced"]["defensive_alignment"]
    assert profiles["balanced"]["defensive_alignment"] < profiles["defensive"]["defensive_alignment"]
    assert profiles["aggressive"]["robot_contact"] > profiles["balanced"]["robot_contact"] > profiles["defensive"]["robot_contact"]
    assert profiles["aggressive"]["goal_for"] > profiles["balanced"]["goal_for"] > profiles["defensive"]["goal_for"]
    assert profiles["aggressive"]["goal_against"] > profiles["balanced"]["goal_against"] > profiles["defensive"]["goal_against"]


def test_approach_puck_env_penalizes_and_terminates_on_puck_contact():
    env = ApproachPuckEnv(seed=4)
    env.reset(seed=4)
    env._puck_position[:] = (-0.35, 0.0)
    env._approach_target[:] = (-0.35 - env.APPROACH_GAP_M, 0.0)
    env._robot_position[:] = (-0.43, 0.0)
    env._robot_velocity[:] = (0.5, 0.0)
    env._previous_approach_distance = float(
        np.linalg.norm(env._robot_position - env._approach_target)
    )

    _, reward, terminated, _, info = env.step(np.asarray([0.0, 1.0], dtype=np.float32))

    assert info["puck_contact"]
    assert not info["safe_stop"]
    assert terminated
    assert "puck_collision_penalty" in info["reward_components"]
    assert reward < -1.5
    env.close()


def test_gentle_contact_env_prefers_slow_touch_over_full_speed_slam():
    def run_contact_episode(target_y_action: float) -> tuple[float, float]:
        env = GentleContactEnv(seed=5)
        env.reset(seed=5)
        env._puck_position[:] = (-0.35, 0.0)
        env._puck_velocity[:] = (0.0, 0.0)
        env._robot_position[:] = (-0.54, 0.0)
        env._robot_velocity[:] = (0.0, 0.0)
        total_return = 0.0
        contact_speed = 0.0
        for _ in range(250):
            _, reward, terminated, truncated, info = env.step(
                np.asarray([0.0, target_y_action], dtype=np.float32)
            )
            total_return += reward
            if terminated or truncated:
                contact_speed = info["relative_contact_speed_mps"]
                break
        env.close()
        return total_return, contact_speed

    fast_return, fast_speed = run_contact_episode(1.0)
    slow_return, slow_speed = run_contact_episode(0.15)

    assert slow_speed < fast_speed
    assert slow_return > fast_return


def test_directed_hit_env_prefers_aligned_goal_shot_and_continues_after_contact():
    def run_hit(puck_x: float, robot_x: float, robot_vx: float, action_y: float):
        env = DirectedHitEnv(seed=6)
        env.reset(seed=6)
        env._puck_position[:] = (puck_x, 0.0)
        env._puck_velocity[:] = (0.0, 0.0)
        env._robot_position[:] = (robot_x, 0.0)
        env._robot_velocity[:] = (robot_vx, 0.0)
        total_reward = 0.0
        done = False
        contacted = False
        useful_contact = False
        for _ in range(10):
            _, reward, done, _, info = env.step(
                np.asarray([0.0, action_y], dtype=np.float32)
            )
            total_reward += reward
            contacted = contacted or info["robot_contact"]
            useful_contact = useful_contact or "contact" in info["reward_components"]
            if done:
                break
        env.close()
        return total_reward, done, contacted, useful_contact

    aligned_reward, aligned_done, aligned_contact, aligned_useful = run_hit(-0.30, -0.40, 0.5, 1.0)
    backward_reward, backward_done, backward_contact, backward_useful = run_hit(-0.40, -0.30, -0.5, -1.0)

    assert not aligned_done and not backward_done
    assert aligned_contact and backward_contact
    assert aligned_useful
    assert not backward_useful
    assert aligned_reward > backward_reward


def test_puck_x_alignment_omits_uncontrollable_y_constants_and_square_route_runs():
    align_env = PuckXAlignmentEnv(seed=7)
    align_env.reset(seed=7)
    _, _, _, _, align_info = align_env.step(np.asarray([0.5, 0.0], dtype=np.float32))
    assert "hold_y_position" not in align_info["reward_components"]
    assert "hold_y_velocity" not in align_info["reward_components"]
    assert "x_alignment" in align_info["reward_components"]
    align_env.close()

    route_env = SquareRouteEnv(seed=7)
    route_env.reset(seed=7)
    _, route_reward, terminated, truncated, route_info = route_env.step(
        np.asarray([0.2, 0.2], dtype=np.float32)
    )
    assert np.isfinite(route_reward)
    assert not terminated
    assert not truncated
    assert "clockwise_progress" in route_info["reward_components"]
    route_env.close()


def test_visual_reward_scenarios_run_and_render_in_digital_twin():
    from PyQt5.QtWidgets import QApplication
    from ai.reward_visual_runner import RewardSimulationReviewWindow

    app = QApplication.instance() or QApplication([])
    window = RewardSimulationReviewWindow(test_summary="pytest smoke check")
    try:
        scenarios = build_reward_scenarios()
        assert len(scenarios) >= 6
        for index in range(len(window.scenarios)):
            window._load_scenario(index)
            for _ in range(5):
                window._on_tick()
            window._set_approval("approved")
        assert len(window.approvals) == 6
    finally:
        window.close()
        app.processEvents()


def _run_tests_then_open_simulation_window() -> int:
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-v"],
        cwd=PROJECT_ROOT,
        check=False,
    )
    summary = (
        "Tests: ALLE TESTS GESLAAGD"
        if completed.returncode == 0
        else f"Tests: FOUT (exit {completed.returncode})"
    )
    os.environ.pop("QT_QPA_PLATFORM", None)
    from ai.reward_visual_runner import run_visual_reward_review

    approvals = run_visual_reward_review(test_summary=summary)
    if approvals:
        print("Goedkeuringsstatus:", approvals)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(_run_tests_then_open_simulation_window())
