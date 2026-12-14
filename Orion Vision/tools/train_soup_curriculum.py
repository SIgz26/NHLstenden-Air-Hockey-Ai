"""Four-stage model-soup curriculum pipeline for the air-hockey SAC agent.

Stages:
  0. Shared base checkpoint (smooth movement + basic puck contact).
  1A. Lateral interception branch (puck tracking, hard anti-corner-stall).
  1B. Strike branch (hit pucks toward the opponent goal).
  2. Grid-search soup of 1A and 1B, scored on goals against + clearances.
  3. Goal-scoring fine-tune against a mixed-opponent field.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import DummyVecEnv

from ai.soup_curriculum_envs import (
    AlignCurriculumEnv,
    HitCurriculumEnv,
    MatchMixEnv,
    SoupBaseEnv,
)

logger = logging.getLogger("soup_curriculum")

_NO_EVAL = False

STAGE0_SEED = 13
SOUP_RATIOS = [(0.7, 0.3), (0.5, 0.5), (0.3, 0.7)]
FINAL_EVAL_SEEDS = (1000, 7000, 8000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default="models/soup_pipeline")
    parser.add_argument("--log-dir", default="training_logs/soup_curriculum")
    parser.add_argument("--final-out", default="models/best_airhockey_model.zip")
    parser.add_argument("--stage0-steps", type=int, default=200_000)
    parser.add_argument("--branch-steps", type=int, default=300_000)
    parser.add_argument("--stage3-steps", type=int, default=400_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--stage0-lr", type=float, default=3e-4)
    parser.add_argument("--branch-lr", type=float, default=1e-4)
    parser.add_argument("--stage3-lr", type=float, default=5e-5)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="Run tiny step/episode counts to verify the pipeline mechanics")
    parser.add_argument("--skip", nargs="*", default=[],
                        choices=["stage0", "stage1a", "stage1b", "stage2", "stage3"],
                        help="Stages to skip (reuse existing checkpoints)")
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def set_constant_lr(model: SAC, lr: float) -> None:
    model.lr_schedule = FloatSchedule(lambda _: lr)
    model.learning_rate = lr
    for optimizer in (model.policy.actor.optimizer, model.policy.critic.optimizer):
        for group in optimizer.param_groups:
            group["lr"] = lr


def train_stage(name: str, env_class, init_path: Path | None, steps: int, lr: float,
               output: Path, log_dir: Path, n_envs: int, seed: int, device: str) -> Path:
    logger.info("=== %s: %d steps, lr=%.6f, init=%s ===", name, steps, lr,
                init_path if init_path else "scratch")
    output.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(env_class, n_envs=n_envs, seed=seed, vec_env_cls=DummyVecEnv)
    eval_env = env_class(seed=seed + 99)
    best_dir = output.parent / f"{name}_best"
    best_dir.mkdir(parents=True, exist_ok=True)
    callbacks = []
    if not _NO_EVAL:
        callbacks.append(EvalCallback(
            eval_env,
            best_model_save_path=str(best_dir),
            log_path=str(best_dir / "eval"),
            eval_freq=max(50_000 // n_envs, 1000),
            n_eval_episodes=10,
            deterministic=True,
            verbose=1,
        ))
    try:
        if init_path is None:
            model = SAC(
                "MlpPolicy", env,
                learning_rate=lr,
                buffer_size=300_000,
                learning_starts=min(10_000, max(1, steps // 10)),
                batch_size=256,
                gamma=0.99,
                tau=0.005,
                gradient_steps=n_envs,
                ent_coef="auto",
                verbose=0,
                device=device,
                tensorboard_log=str(log_dir),
                seed=seed,
            )
        else:
            model = SAC.load(str(init_path), env=env, device=device)
            model.learning_starts = 0
            model.replay_buffer.reset()
            model.tensorboard_log = str(log_dir)
        set_constant_lr(model, lr)
        model.learn(
            total_timesteps=steps,
            reset_num_timesteps=False,
            tb_log_name=f"SAC_{name}",
            callback=callbacks or None,
            progress_bar=False,
        )
    finally:
        env.close()
        eval_env.close()

    best_checkpoint = best_dir / "best_model.zip"
    if best_checkpoint.is_file():
        shutil.copy2(best_checkpoint, output)
        logger.info("Saved best checkpoint for %s: %s", name, output)
    else:
        model.save(str(output))
        logger.info("Saved final checkpoint for %s: %s", name, output)
    return output


def make_soup(model_a: Path, model_b: Path, weight_a: float, out: Path) -> Path:
    """Element-wise weighted mean of two policy state dicts."""
    base = SAC.load(str(model_a))
    other_sd = SAC.load(str(model_b)).policy.state_dict()
    merged = {
        key: weight_a * tensor_a + (1.0 - weight_a) * other_sd[key]
        for key, tensor_a in base.policy.state_dict().items()
    }
    base.policy.load_state_dict(merged)
    out.parent.mkdir(parents=True, exist_ok=True)
    base.save(str(out))
    return out


def evaluate_model(model_path: Path, episodes: int, seed: int, max_steps: int = 1000) -> dict:
    model = SAC.load(str(model_path))
    env = MatchMixEnv(max_episode_steps=max_steps, seed=seed)
    wins = 0
    draws = 0
    goals_for = 0
    goals_against = 0
    clears = 0
    for ep in range(episodes):
        obs, _ = env.reset()
        ep_for = 0
        ep_against = 0
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            components = info.get("reward_components") or {}
            if components.get("clear_bonus"):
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
    score = (clears / episodes) - (goals_against / episodes)
    return {
        "win_rate": 100.0 * wins / episodes,
        "goals_for": goals_for,
        "goals_against": goals_against,
        "clears": clears,
        "draws": draws,
        "score": score,
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    global _NO_EVAL
    _NO_EVAL = args.no_eval
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)

    if args.smoke:
        args.stage0_steps = min(args.stage0_steps, 2_000)
        args.branch_steps = min(args.branch_steps, 2_000)
        args.stage3_steps = min(args.stage3_steps, 2_000)
        args.eval_episodes = min(args.eval_episodes, 10)

    out_root = resolve_path(args.out_root)
    log_dir = resolve_path(args.log_dir)
    stage0_path = out_root / "stage0_base.zip"
    stage1a_path = out_root / "stage1a_align.zip"
    stage1b_path = out_root / "stage1b_hit.zip"
    stage2_path = out_root / "stage2_soup.zip"
    stage3_path = out_root / "stage3_finetuned.zip"

    skip = set(args.skip)
    run_dir_name = str(time.time_ns())
    stage_log_root = log_dir / run_dir_name

    if "stage0" not in skip:
        train_stage("stage0", SoupBaseEnv, None, args.stage0_steps, args.stage0_lr,
                    stage0_path, stage_log_root / "stage0", args.n_envs, STAGE0_SEED, device)
    else:
        logger.info("Skipping stage0, reusing %s", stage0_path)

    if "stage1a" not in skip:
        train_stage("stage1a_align", AlignCurriculumEnv, stage0_path, args.branch_steps,
                    args.branch_lr, stage1a_path, stage_log_root / "stage1a",
                    args.n_envs, STAGE0_SEED + 10_000, device)
    else:
        logger.info("Skipping stage1a, reusing %s", stage1a_path)

    if "stage1b" not in skip:
        train_stage("stage1b_hit", HitCurriculumEnv, stage0_path, args.branch_steps,
                    args.branch_lr, stage1b_path, stage_log_root / "stage1b",
                    args.n_envs, STAGE0_SEED + 20_000, device)
    else:
        logger.info("Skipping stage1b, reusing %s", stage1b_path)

    best_soup: Path | None = None
    if "stage2" not in skip:
        results = []
        for weight_a, weight_b in SOUP_RATIOS:
            tag = f"{int(weight_a * 10)}_{int(weight_b * 10)}"
            soup_path = out_root / f"stage2_soup_{tag}.zip"
            make_soup(stage1a_path, stage1b_path, weight_a, soup_path)
            summary = evaluate_model(soup_path, args.eval_episodes, 1000)
            results.append((tag, summary))
            logger.info("Soup %s: win=%.1f%% gf=%d ga=%d clears=%d score=%.2f",
                        tag, summary["win_rate"], summary["goals_for"],
                        summary["goals_against"], summary["clears"], summary["score"])
        best_tag, best_summary = max(results, key=lambda item: item[1]["score"])
        best_soup = out_root / f"stage2_soup_{best_tag}.zip"
        shutil.copy2(best_soup, stage2_path)
        logger.info("Best soup %s (score %.2f) copied to %s", best_tag,
                    best_summary["score"], stage2_path)
    else:
        logger.info("Skipping stage2, reusing %s", stage2_path)
        best_soup = stage2_path

    if "stage3" not in skip:
        train_stage("stage3_finetuned", MatchMixEnv, best_soup, args.stage3_steps,
                    args.stage3_lr, stage3_path, stage_log_root / "stage3",
                    args.n_envs, STAGE0_SEED + 30_000, device)
        shutil.copy2(stage3_path, resolve_path(args.final_out))
        logger.info("Installed stage3 as %s", resolve_path(args.final_out))

    # Final logging: 100-episode win rate over 3 fixed seeds.
    final_model = stage3_path if stage3_path.is_file() else stage2_path
    logger.info("Final evaluation of %s over %d seeds:", final_model, len(FINAL_EVAL_SEEDS))
    for seed in FINAL_EVAL_SEEDS:
        summary = evaluate_model(final_model, args.eval_episodes, seed)
        logger.info("  seed %d: win=%.1f%% gf=%d ga=%d clears=%d draws=%d",
                    seed, summary["win_rate"], summary["goals_for"],
                    summary["goals_against"], summary["clears"], summary["draws"])


if __name__ == "__main__":
    main()
