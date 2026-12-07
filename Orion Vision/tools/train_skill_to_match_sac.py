"""Staged SAC pipeline: dense skill envs -> full air-hockey match env.

Each stage warm-starts from the previous stage's best checkpoint. All stages
share the 12D observation and 2D action spaces, so policy weights transfer.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import logging
import shutil
import time

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from ai.air_hockey_env import AirHockeyGymEnv
from ai.puck_x_alignment_env import MovingPuckXAlignmentEnv, PuckXAlignmentEnv
from ai.sac_skill_envs import ApproachPuckEnv, DirectedHitEnv, GentleContactEnv
from research.analytics import evaluate_model

logger = logging.getLogger("train_skill_to_match")

ROOT_DIR = Path(__file__).resolve().parents[1]

# (label, env class, env kwargs, timesteps, eval env kwargs)
SKILL_STAGES = (
    ("Stage 1: Puck X alignment", PuckXAlignmentEnv, {}, 100_000, {}),
    ("Stage 2: Moving puck X alignment", MovingPuckXAlignmentEnv, {}, 100_000, {}),
    ("Stage 3: Approach puck", ApproachPuckEnv, {}, 150_000, {}),
    ("Stage 4: Gentle contact", GentleContactEnv, {}, 150_000, {}),
    ("Stage 5: Directed hit", DirectedHitEnv, {}, 200_000, {}),
)
MATCH_STAGES = (
    ("Stage 6: Match, no opponent", AirHockeyGymEnv, {"reward_mode": "aggressive", "opponent_type": "none"}, 300_000, {"reward_mode": "aggressive", "opponent_type": "none"}),
    ("Stage 7: Match, static opponent", AirHockeyGymEnv, {"reward_mode": "aggressive", "opponent_type": "static"}, 300_000, {"reward_mode": "aggressive", "opponent_type": "static"}),
    ("Stage 8: Match, complex opponent", AirHockeyGymEnv, {"reward_mode": "aggressive", "opponent_type": "complex"}, 500_000, {"reward_mode": "aggressive", "opponent_type": "complex"}),
)
EVAL_INTERVAL_TIMESTEPS = 20_000


def linear_schedule(initial_value: float, final_value: float = 1e-5):
    def schedule(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return schedule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Skill-to-match SAC pipeline")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--output", default="models/best_skill2match.zip")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--no-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from ai.sac_controller import get_torch_runtime

    torch = get_torch_runtime()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device %s", device)

    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_id = str(time.time_ns())
    stages = SKILL_STAGES + MATCH_STAGES
    model = None
    checkpoints = []

    for stage_index, (label, env_class, env_kwargs, steps, eval_kwargs) in enumerate(stages):
        logger.info("%s (%d timesteps)", label, steps)
        kwargs = dict(env_kwargs)
        kwargs["seed"] = args.seed + stage_index
        if args.n_envs > 1:
            try:
                env = make_vec_env(
                    env_class,
                    n_envs=args.n_envs,
                    vec_env_cls=SubprocVecEnv,
                    env_kwargs=kwargs,
                )
            except Exception as exc:
                logger.warning("SubprocVecEnv failed (%s); single env fallback", exc)
                args.n_envs = 1
                env = env_class(**kwargs)
        else:
            env = env_class(**kwargs)

        eval_kwargs2 = dict(eval_kwargs)
        eval_kwargs2["seed"] = args.seed + 1000 + stage_index
        eval_env = env_class(**eval_kwargs2)

        best_dir = ROOT_DIR / "models" / "skill2match_runs" / run_id / f"stage{stage_index + 1}" / "best"
        best_dir.mkdir(parents=True, exist_ok=True)

        callbacks = []
        if not args.no_eval:
            callbacks.append(
                EvalCallback(
                    eval_env,
                    best_model_save_path=str(best_dir),
                    eval_freq=max(EVAL_INTERVAL_TIMESTEPS // max(args.n_envs, 1), 1),
                    n_eval_episodes=10,
                    deterministic=True,
                    verbose=1,
                )
            )

        if model is None:
            model = SAC(
                "MlpPolicy",
                env,
                learning_rate=linear_schedule(args.learning_rate, 1e-5),
                batch_size=256,
                gamma=0.99,
                tau=0.001,
                buffer_size=args.buffer_size,
                learning_starts=10_000,
                ent_coef="auto",
                verbose=0,
                device=device,
                tensorboard_log=str(ROOT_DIR / "sac_air_hockey_tensorboard"),
            )
        else:
            source = checkpoints[-1] if checkpoints else None
            if source is not None and Path(source).is_file():
                try:
                    model = SAC.load(str(source), env=env, device=device)
                    logger.info("Warm-started %s from %s", label, source)
                except Exception as exc:
                    logger.warning("Warm-start failed (%s); continuing with set_env", exc)
                    model.set_env(env)
            else:
                model.set_env(env)

        try:
            model.learn(
                total_timesteps=steps,
                reset_num_timesteps=False,
                tb_log_name=f"SAC_skill2match_stage{stage_index + 1}",
                callback=callbacks,
                progress_bar=False,
            )
        finally:
            env.close()
            eval_env.close()

        best_checkpoint = best_dir / "best_model.zip"
        stage_output = output_path.with_name(
            f"{output_path.stem}_stage{stage_index + 1}.zip"
        )
        source = best_checkpoint if best_checkpoint.is_file() else None
        stage_output.parent.mkdir(parents=True, exist_ok=True)
        if source is not None:
            shutil.copy2(source, stage_output)
        else:
            model.save(str(stage_output))
        checkpoints.append(stage_output)
        logger.info("Saved %s -> %s", label, stage_output)

    logger.info("Evaluating final model vs complex opponent...")
    _, summary = evaluate_model(
        checkpoints[-1],
        episodes=args.eval_episodes,
        reward_mode="balanced",
        seed=1000,
        opponent_type="complex",
    )
    logger.info("Final: %s", summary)

    logger.info("Evaluating all stage checkpoints vs complex opponent...")
    results = []
    for path in checkpoints:
        try:
            _, s = evaluate_model(
                path,
                episodes=args.eval_episodes,
                reward_mode="balanced",
                seed=1000,
                opponent_type="complex",
            )
            results.append((s["win_rate"], s["goals_for"] - s["goals_against"],
                            s["avg_episode_return"], path))
            logger.info(
                "%s win=%.1f%% gf=%d ga=%d ret=%.2f",
                Path(path).name, s["win_rate"], s["goals_for"], s["goals_against"], s["avg_episode_return"],
            )
        except Exception as exc:
            logger.warning("Eval failed for %s (%s)", path, exc)

    if results:
        best = max(results)
        logger.info("Best checkpoint: %s (win=%.1f%%)", Path(best[3]).name, best[0])
        shutil.copy2(best[3], output_path)
        logger.info("Copied best checkpoint to %s", output_path)


if __name__ == "__main__":
    main()
