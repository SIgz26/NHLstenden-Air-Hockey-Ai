"""Evaluate defense-aligned checkpoints on the match env: goals, win rate, corner-stall."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from stable_baselines3 import SAC

from ai.air_hockey_env import AirHockeyGymEnv

RUN_DIR = PROJECT_ROOT / "models" / "defense_sac_runs" / "1796641700383880700"
CHECKPOINTS = {
    "aligned_stage1": RUN_DIR / "static_alignment" / "best" / "best_model.zip",
    "aligned_stage2": RUN_DIR / "moving_puck_defense" / "best" / "best_model.zip",
}
EPISODES = 100
MAX_STEPS = 800
SEED = 1000


def evaluate(name: str, path: Path) -> None:
    model = SAC.load(str(path))
    env = AirHockeyGymEnv(
        reward_mode="aggressive",
        opponent_type="complex",
        max_episode_steps=MAX_STEPS,
        seed=SEED,
    )
    half_length = env.FIELD_LENGTH_M / 2.0
    max_y = env.FIELD_WIDTH_M / 2.0
    wins = 0
    draws = 0
    goals_for = 0
    goals_against = 0
    wall_steps = 0
    stall_steps = 0
    total_steps = 0
    for ep in range(EPISODES):
        obs, _ = env.reset()
        ep_for = 0
        ep_against = 0
        prev_dist = float(np.linalg.norm(env._puck_position - env._robot_position))
        for _ in range(MAX_STEPS):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            pos = env._robot_position
            dist = float(np.linalg.norm(env._puck_position - pos))
            near_wall = abs(pos[0] + half_length) < 0.05 or abs(pos[1]) > max_y - 0.05
            slow = float(np.linalg.norm(env._robot_velocity)) < 0.05
            approaching = dist < prev_dist
            prev_dist = dist
            total_steps += 1
            if near_wall:
                wall_steps += 1
                if slow and not approaching:
                    stall_steps += 1
            if info.get("goal_scored"):
                if info.get("scored_for") == "robot":
                    ep_for += 1
                    goals_for += 1
                else:
                    ep_against += 1
                    goals_against += 1
            if terminated or truncated:
                break
        if ep_for > ep_against:
            wins += 1
        elif ep_for == ep_against:
            draws += 1
    print(f"{name}: goals_for={goals_for} goals_against={goals_against} "
          f"win_rate={100*wins/EPISODES:.1f}% draws={draws} "
          f"wall={100*wall_steps/total_steps:.1f}% stall={100*stall_steps/total_steps:.1f}%")


for name, path in CHECKPOINTS.items():
    if path.is_file():
        evaluate(name, path)
    else:
        print(f"{name}: MISSING {path}")
