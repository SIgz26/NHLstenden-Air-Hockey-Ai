"""Headless staged SAC trainer for the full air-hockey match environment.

Uses balanced reward mode and the staged curriculum (no opponent -> static ->
complex). Saves the best evaluation checkpoint per stage and a final model.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import logging
import time

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    EvalCallback,
    StopTrainingOnNoModelImprovement,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from ai.air_hockey_env import AirHockeyGymEnv
from research.analytics import evaluate_model

logger = logging.getLogger("train_match_sac")

ROOT_DIR = Path(__file__).resolve().parents[1]

STAGES = (
    ("Stage 1: No Opponent", "none"),
    ("Stage 2: Static Opponent", "static"),
    ("Stage 3: Complex Opponent", "complex"),
)
STAGE_WEIGHTS = (0.25, 0.30, 0.45)
EVAL_INTERVAL_TIMESTEPS = 50_000


def linear_schedule(initial_value: float, final_value: float = 1e-5):
    def schedule(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return schedule


class AirHockeyMetricsCallback(BaseCallback):
    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.goals_for = 0
        self.goals_against = 0
        self.robot_contacts = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if isinstance(infos, (list, tuple)):
            for info in infos:
                if info.get("robot_contact", False):
                    self.robot_contacts += 1
                if info.get("scored_for") == "robot":
                    self.goals_for += 1
                elif info.get("scored_for") == "opponent":
                    self.goals_against += 1
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless staged SAC match-trainer")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--reward-mode", default="aggressive")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--baseline", default=None, help="Checkpoint to warm-start stage 1 from")
    parser.add_argument("--output", default="models/best_match_sac.zip")
    parser.add_argument("--log-dir", default="training_logs/best_match_run")
    parser.add_argument("--seed", type=int, default=42)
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

    log_dir = ROOT_DIR / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    stage_steps = [int(args.total_timesteps * w) for w in STAGE_WEIGHTS]
    stage_steps[-1] += args.total_timesteps - sum(stage_steps)
    logger.info("Stage plan: %s", dict(zip([s[1] for s in STAGES], stage_steps)))

    model = None
    run_id = str(time.time_ns())

    for stage_index, ((stage_label, opponent_type), stage_total) in enumerate(
        zip(STAGES, stage_steps)
    ):
        logger.info("%s (%d timesteps)", stage_label, stage_total)
        if args.n_envs > 1:
            try:
                env = make_vec_env(
                    AirHockeyGymEnv,
                    n_envs=args.n_envs,
                    vec_env_cls=SubprocVecEnv,
                    env_kwargs={
                        "reward_mode": args.reward_mode,
                        "opponent_type": opponent_type,
                        "seed": args.seed + stage_index,
                    },
                )
            except Exception as exc:
                logger.warning("SubprocVecEnv failed (%s); falling back to single env", exc)
                args.n_envs = 1
                env = AirHockeyGymEnv(
                    reward_mode=args.reward_mode,
                    opponent_type=opponent_type,
                    seed=args.seed + stage_index,
                )
        else:
            env = AirHockeyGymEnv(
                reward_mode=args.reward_mode,
                opponent_type=opponent_type,
                seed=args.seed + stage_index,
            )

        eval_env = AirHockeyGymEnv(
            reward_mode=args.reward_mode,
            opponent_type=opponent_type,
            seed=args.seed + 1000,
        )
        best_dir = ROOT_DIR / "models" / "best_match_runs" / run_id / f"stage{stage_index + 1}" / "best"
        best_dir.mkdir(parents=True, exist_ok=True)

        callbacks = [AirHockeyMetricsCallback()]
        if not args.no_eval:
            stop_callback = StopTrainingOnNoModelImprovement(
                max_no_improvement_evals=None,
                min_evals=999,
                verbose=0,
            )
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path=str(best_dir),
                eval_freq=max(EVAL_INTERVAL_TIMESTEPS // max(args.n_envs, 1), 1),
                n_eval_episodes=10,
                deterministic=True,
                verbose=1,
            )
            callbacks.append(eval_callback)

        if model is None:
            baseline = Path(args.baseline).expanduser() if args.baseline else None
            baseline_stage_index = 0
            if baseline is not None:
                if not baseline.is_absolute():
                    baseline = ROOT_DIR / baseline
                if baseline.is_file() and stage_index == baseline_stage_index:
                    try:
                        candidate = SAC.load(str(baseline), env=env)
                        candidate.set_env(env)
                        model = candidate
                        logger.info("Warm-started stage 1 from %s", baseline)
                    except Exception as exc:
                        logger.warning("Could not warm-start from %s (%s); training fresh", baseline, exc)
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
            model.set_env(env)

        try:
            model.learn(
                total_timesteps=stage_total,
                reset_num_timesteps=False,
                tb_log_name=f"SAC_{args.reward_mode}_stage{stage_index + 1}",
                callback=CallbackList(callbacks),
                progress_bar=False,
            )
        finally:
            env.close()
            eval_env.close()

        stage_output = output_path.with_name(
            f"{output_path.stem}_stage{stage_index + 1}.zip"
        ) if stage_index < len(STAGES) - 1 else output_path
        best_checkpoint = best_dir / "best_model.zip"
        if stage_index == len(STAGES) - 1 and best_checkpoint.is_file():
            import shutil

            shutil.copy2(best_checkpoint, stage_output)
            logger.info("Saved best stage-3 checkpoint to %s", stage_output)
        else:
            stage_output.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(stage_output))
            logger.info("Saved stage-%d model to %s", stage_index + 1, stage_output)

    final_model = output_path
    if not args.no_eval:
        logger.info("Evaluating final model vs complex opponent...")
        _, summary = evaluate_model(
            final_model,
            episodes=50,
            reward_mode="balanced",
            seed=1000,
            opponent_type="complex",
        )
        logger.info("Final evaluation: %s", summary)


if __name__ == "__main__":
    main()
