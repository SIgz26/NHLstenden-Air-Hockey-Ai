"""Heat map of the mallet position for a trained model, per env run.

Records the robot position every step over several episodes, bins it into a
grid over the table, and saves a PNG with the current goal/corner context.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import SAC

from ai.air_hockey_env import AirHockeyGymEnv

ROOT_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--opponent", default="complex")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--grid-x", type=int, default=9)
    parser.add_argument("--grid-y", type=int, default=9)
    parser.add_argument("--out", default="research/heatmaps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = AirHockeyGymEnv(
        reward_mode="aggressive",
        opponent_type=args.opponent,
        max_episode_steps=args.max_steps,
        seed=args.seed,
    )
    model = SAC.load(args.model, env=env)

    half_length = env.FIELD_LENGTH_M / 2.0
    half_width = env.FIELD_WIDTH_M / 2.0
    x_lim = (-half_length, half_length)
    y_lim = (-half_width, half_width)

    grid = np.zeros((args.grid_y, args.grid_x), dtype=np.int32)
    corner_stall_steps = 0
    total_steps = 0
    goals_for = 0
    goals_against = 0
    step_positions: list[np.ndarray] = []

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        prev_puck_distance = None
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _reward, terminated, truncated, info = env.step(action)
            pos = env._robot_position.copy()
            total_steps += 1
            step_positions.append(pos.copy())
            ix = int(((pos[0] - x_lim[0]) / (x_lim[1] - x_lim[0])) * args.grid_x)
            iy = int(((pos[1] - y_lim[0]) / (y_lim[1] - y_lim[0])) * args.grid_y)
            ix = int(np.clip(ix, 0, args.grid_x - 1))
            iy = int(np.clip(iy, 0, args.grid_y - 1))
            grid[iy, ix] += 1
            vel = np.linalg.norm(env._robot_velocity)
            near_back = abs(float(pos[0] + half_length)) < 0.05
            near_side = abs(float(pos[1])) > (half_width - 0.05)
            if (near_back or near_side) and vel < 0.05:
                dist = float(np.linalg.norm(pos - env._puck_position))
                if prev_puck_distance is not None and prev_puck_distance <= dist:
                    corner_stall_steps += 1
            prev_puck_distance = float(np.linalg.norm(pos - env._puck_position))
            if info.get("scored_for") == "robot":
                goals_for += 1
            elif info.get("scored_for") == "opponent":
                goals_against += 1
            done = terminated or truncated

    rate = grid / max(1, np.max(grid))

    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    ax = axes[0]
    ax.set_facecolor("#1a2f1a")
    im = ax.imshow(
        rate, origin="lower", cmap="inferno",
        extent=[x_lim[0], x_lim[1], y_lim[0], y_lim[1]],
        interpolation="nearest", aspect="auto",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Share of steps (normalized)", fontsize=9)
    ax.add_patch(plt.Rectangle((x_lim[1] - 0.14, -env.GOAL_WIDTH_M / 2.0), 0.14, env.GOAL_WIDTH_M, color="#3ddc97", alpha=0.6))
    ax.add_patch(plt.Rectangle((x_lim[0], -env.GOAL_WIDTH_M / 2.0), 0.14, env.GOAL_WIDTH_M, color="#ef4444", alpha=0.6))
    ax.set_xlabel("Length (m), + toward opponent goal", fontsize=10)
    ax.set_ylabel("Width (m)", fontsize=10)
    ax.set_title(f"{args.label}\nmallet position over {args.episodes} episodes", fontsize=13)
    ax.set_xticks(np.linspace(x_lim[0], x_lim[1], 10))
    ax.set_yticks(np.linspace(y_lim[0], y_lim[1], 10))

    ax2 = axes[1]
    ax2.set_facecolor("#f3f4f6")
    ax2.axis("off")
    corner_grid = grid[:, 0].astype(float)
    ax2.text(0.02, 0.95, f"{args.label}", fontsize=16, fontweight="bold", transform=ax2.transAxes, va="top")
    stats = (
        f"Episodes: {args.episodes}  ({total_steps} steps)\n"
        f"Goals for/against: {goals_for}/{goals_against}\n"
        f"Corner-stall steps: {corner_stall_steps} ({100.0*corner_stall_steps/max(1,total_steps):.1f}%)\n"
        f"Back-corner share (own goal side, |y| near max):\n"
        f"  low |y| (own-goal area): {grid[:, :2].sum()/max(1,total_steps)*100:.1f}%\n"
        f"  high |y| (side corner): {(grid[:3, :2].sum() + grid[-3:, :2].sum())/max(1,total_steps)*100:.1f}%\n"
        f"Peak cell share: {rate.max()*100:.1f}%"
    )
    ax2.text(0.02, 0.72, stats, fontsize=11, family="monospace", transform=ax2.transAxes, va="top")
    ax2.add_patch(plt.Rectangle((0.02, 0.03), 0.96, 0.28, color="#111827", transform=ax2.transAxes, alpha=0.9))
    ax2.text(0.05, 0.22,
             "How to read: bright red = steps spent there (high frequency).\n"
             "Green = opponent goal area, red = own goal area.\n"
             "Corners/back area = defensive positioning vs active chasing.",
             fontsize=9.5, color="white", transform=ax2.transAxes, va="center")

    out_dir = ROOT_DIR / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.label.replace(' ', '_').replace('/', '_')}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()

