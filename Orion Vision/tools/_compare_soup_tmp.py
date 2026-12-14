"""Compare soup pipeline checkpoints vs complex opponent, incl. corner-stall."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from stable_baselines3 import SAC

from ai.air_hockey_env import AirHockeyGymEnv

MODELS = {
    "stage2_soup_5_5": PROJECT_ROOT / "models/soup_pipeline/stage2_soup.zip",
    "stage3_finetuned": PROJECT_ROOT / "models/soup_pipeline/stage3_finetuned.zip",
    "old_soup": PROJECT_ROOT / "models/souped_model.zip",
}
EPISODES = 100
MAX_STEPS = 1000
SEED = 1000


def evaluate(name: str, path: Path) -> None:
    if not path.is_file():
        print(f"{name}: MISSING {path}")
        return
    model = SAC.load(str(path))
    env = AirHockeyGymEnv(reward_mode="aggressive", opponent_type="complex",
                          max_episode_steps=MAX_STEPS, seed=SEED)
    half_length = env.FIELD_LENGTH_M / 2.0
    max_y = env.FIELD_WIDTH_M / 2.0
    wins = draws = goals_for = goals_against = clears = 0
    wall = stall = total = 0
    for ep in range(EPISODES):
        obs, _ = env.reset()
        ep_for = ep_against = 0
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
            total += 1
            if near_wall:
                wall += 1
                if slow and not approaching:
                    stall += 1
            comp = info.get("reward_components") or {}
            if comp.get("clear_bonus"):
                clears += 1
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
    env.close()
    print(f"{name}: win={100*wins/EPISODES:.1f}% gf={goals_for} ga={goals_against} "
          f"clears={clears} draws={draws} wall={100*wall/total:.1f}% stall={100*stall/total:.1f}%")


for name, path in MODELS.items():
    evaluate(name, path)
