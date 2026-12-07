"""Resume match-stage SAC training from a given checkpoint.

Runs only the match stages (no opponent -> static -> complex) with warm-start
from an existing checkpoint, saving the best stage checkpoint per stage.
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
from research.analytics import evaluate_model

logger = logging.getLogger("resume_match")
ROOT_DIR = Path(__file__).resolve().parents[1]

MATCH_STAGES = (
    ("Match, static opponent", {"reward_mode": "aggressive", "opponent_type": "static"}, 300_000, {"reward_mode": "aggressive", "opponent_type": "static"}),
    ("Match, complex opponent", {"reward_mode": "aggressive", "opponent_type": "complex"}, 500_000, {"reward_mode": "aggressive", "opponent_type": "complex"}),
)


def linear_schedule(initial_value: float, final_value: float = 1e-5):
    def schedule(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return schedule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", required=True, help="Checkpoint to warm-start from")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--output", default="models/best_resume_match.zip")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--start-stage", type=int, default=1, choices=(1, 2), help="1 = static stage, 2 = complex stage")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from ai.sac_controller import get_torch_runtime
    torch = get_torch_runtime()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device %s", device)

    init_path = Path(args.init).expanduser()
    if not init_path.is_absolute():
        init_path = ROOT_DIR / init_path
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_id = str(time.time_ns())
    stages = MATCH_STAGES[args.start_stage - 1:]
    model = None
    checkpoints = []

    for stage_index, (label, env_kwargs, steps, eval_kwargs) in enumerate(stages):
        logger.info("%s (%d timesteps)", label, steps)
        stage_no = args.start_stage + stage_index
        kwargs = dict(env_kwargs)
        kwargs["seed"] = args.seed + stage_no
        if args.n_envs > 1:
            try:
                env = make_vec_env(AirHockeyGymEnv, n_envs=args.n_envs, vec_env_cls=SubprocVecEnv, env_kwargs=kwargs)
            except Exception as exc:
                logger.warning("SubprocVecEnv failed (%s); single env fallback", exc)
                args.n_envs = 1
                env = AirHockeyGymEnv(**kwargs)
        else:
            env = AirHockeyGymEnv(**kwargs)

        eval_kwargs2 = dict(eval_kwargs)
        eval_kwargs2["seed"] = args.seed + 1000 + stage_no
        eval_env = AirHockeyGymEnv(**eval_kwargs2)

        best_dir = ROOT_DIR / "models" / "resume_match_runs" / run_id / f"stage{stage_no}" / "best"
        best_dir.mkdir(parents=True, exist_ok=True)

        callbacks = []
        if not args.no_eval:
            callbacks.append(
                EvalCallback(
                    eval_env,
                    best_model_save_path=str(best_dir),
                    eval_freq=max(20_000 // max(args.n_envs, 1), 1),
                    n_eval_episodes=10,
                    deterministic=True,
                    verbose=1,
                )
            )

        if model is None:
            model = SAC.load(str(init_path), env=env, device=device)
            logger.info("Warm-started %s from %s", label, init_path)
        else:
            source = checkpoints[-1] if checkpoints else None
            if source is not None and Path(source).is_file():
                model = SAC.load(str(source), env=env, device=device)
                logger.info("Warm-started %s from %s", label, source)
            else:
                model.set_env(env)
        # lower LR for fine-tuning: constant schedule + update optimizers directly
        from stable_baselines3.common.utils import FloatSchedule
        model.lr_schedule = FloatSchedule(lambda _: args.learning_rate)
        model.learning_rate = args.learning_rate
        for optimizer in (model.policy.actor.optimizer, model.policy.critic.optimizer):
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate

        try:
            model.learn(
                total_timesteps=steps,
                reset_num_timesteps=False,
                tb_log_name=f"SAC_resume_stage{stage_no}",
                callback=callbacks,
                progress_bar=False,
            )
        finally:
            env.close()
            eval_env.close()

        best_checkpoint = best_dir / "best_model.zip"
        stage_output = output_path.with_name(f"{output_path.stem}_stage{stage_no}.zip")
        source = best_checkpoint if best_checkpoint.is_file() else None
        stage_output.parent.mkdir(parents=True, exist_ok=True)
        if source is not None:
            shutil.copy2(source, stage_output)
        else:
            model.save(str(stage_output))
        checkpoints.append(stage_output)
        logger.info("Saved %s -> %s", label, stage_output)

    logger.info("Evaluating stage checkpoints vs complex opponent...")
    results = []
    for path in checkpoints:
        try:
            _, s = evaluate_model(path, episodes=args.eval_episodes, reward_mode="aggressive", seed=1000, opponent_type="complex")
            results.append((s["win_rate"], s["goals_for"] - s["goals_against"], s["avg_episode_return"], path))
            logger.info("%s win=%.1f%% gf=%d ga=%d ret=%.2f", Path(path).name, s["win_rate"], s["goals_for"], s["goals_against"], s["avg_episode_return"])
        except Exception as exc:
            logger.warning("Eval failed for %s (%s)", path, exc)

    if results:
        best = max(results)
        logger.info("Best checkpoint: %s (win=%.1f%%)", Path(best[3]).name, best[0])
        shutil.copy2(best[3], output_path)
        logger.info("Copied best checkpoint to %s", output_path)


if __name__ == "__main__":
    main()
