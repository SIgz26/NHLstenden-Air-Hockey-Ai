"""Headless staged SAC trainer for the full air-hockey match environment.

Uses the staged curriculum (no opponent -> static -> complex).
Saves the best evaluation checkpoint per stage and a final model.
"""

from __future__ import annotations

import argparse
from collections import deque
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from ai.air_hockey_env import AirHockeyGymEnv
from ai.sac_controller import get_torch_runtime
from research.analytics import evaluate_model

logger = logging.getLogger("train_match_sac")

STAGES = (
    ("Stage 1: No Opponent", "none"),
    ("Stage 2: Static Opponent", "static"),
    ("Stage 3: Complex Opponent", "complex"),
)
STAGE_WEIGHTS = (0.25, 0.30, 0.45)
EVAL_INTERVAL_TIMESTEPS = 500_000


def linear_schedule(initial_value: float, final_value: float = 1e-5):
    """Linear schedule callable for SB3."""
    def schedule(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return schedule


class AirHockeyMetricsCallback(BaseCallback):
    """Logs rolling window (per-episode) Air Hockey domain metrics to TensorBoard."""

    def __init__(self, window_size: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.window_size = window_size
        self.goals_for_window: deque[float] = deque(maxlen=window_size)
        self.goals_against_window: deque[float] = deque(maxlen=window_size)
        self.contacts_window: deque[float] = deque(maxlen=window_size)

        self._ep_goals_for: np.ndarray | None = None
        self._ep_goals_against: np.ndarray | None = None
        self._ep_contacts: np.ndarray | None = None

    def _on_training_start(self) -> None:
        n_envs = self.training_env.num_envs
        self._ep_goals_for = np.zeros(n_envs, dtype=np.float32)
        self._ep_goals_against = np.zeros(n_envs, dtype=np.float32)
        self._ep_contacts = np.zeros(n_envs, dtype=np.float32)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for i, info in enumerate(infos):
            if info.get("robot_contact", False):
                self._ep_contacts[i] += 1
            if info.get("scored_for") == "robot":
                self._ep_goals_for[i] += 1
            elif info.get("scored_for") == "opponent":
                self._ep_goals_against[i] += 1

            if dones[i]:
                self.goals_for_window.append(self._ep_goals_for[i])
                self.goals_against_window.append(self._ep_goals_against[i])
                self.contacts_window.append(self._ep_contacts[i])

                self._ep_goals_for[i] = 0.0
                self._ep_goals_against[i] = 0.0
                self._ep_contacts[i] = 0.0

        if len(self.goals_for_window) > 0 and self.n_calls % 1000 == 0:
            self.logger.record("air_hockey/ep_goals_for_mean", np.mean(self.goals_for_window))
            self.logger.record("air_hockey/ep_goals_against_mean", np.mean(self.goals_against_window))
            self.logger.record("air_hockey/ep_contacts_mean", np.mean(self.contacts_window))

        return True


def create_env(
    n_envs: int,
    reward_mode: str,
    opponent_type: str,
    seed: int,
    use_subproc: bool = True,
) -> VecEnv:
    """Creates a properly seeded and Monitor-wrapped VecEnv."""
    vec_cls = SubprocVecEnv if (use_subproc and n_envs > 1) else DummyVecEnv
    try:
        return make_vec_env(
            AirHockeyGymEnv,
            n_envs=n_envs,
            seed=seed,
            vec_env_cls=vec_cls,
            env_kwargs={
                "reward_mode": reward_mode,
                "opponent_type": opponent_type,
            },
        )
    except Exception as exc:
        if vec_cls is SubprocVecEnv:
            logger.warning("SubprocVecEnv failed (%s); falling back to DummyVecEnv", exc)
            return make_vec_env(
                AirHockeyGymEnv,
                n_envs=n_envs,
                seed=seed,
                vec_env_cls=DummyVecEnv,
                env_kwargs={
                    "reward_mode": reward_mode,
                    "opponent_type": opponent_type,
                },
            )
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless staged SAC match-trainer")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--reward-mode", default="aggressive")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--buffer-size", type=int, default=500_000)
    parser.add_argument("--baseline", default=None, help="Checkpoint to warm-start stage 1 from")
    parser.add_argument("--output", default="models/best_match_sac.zip")
    parser.add_argument("--log-dir", default="training_logs/best_match_run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument(
        "--keep-buffer-between-stages",
        action="store_true",
        help="Retain old stage transitions in the replay buffer when switching opponents",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    torch = get_torch_runtime()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    log_dir = Path(args.log_dir).expanduser()
    if not log_dir.is_absolute():
        log_dir = PROJECT_ROOT / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    stage_steps = [int(args.total_timesteps * w) for w in STAGE_WEIGHTS]
    stage_steps[-1] += args.total_timesteps - sum(stage_steps)
    logger.info("Stage plan: %s", dict(zip([s[1] for s in STAGES], stage_steps)))

    # Adaptive learning rate decaying across curriculum stages
    stage_lrs = [args.learning_rate, args.learning_rate * 0.5, args.learning_rate * 0.25]

    model: SAC | None = None
    run_id = str(time.time_ns())

    for stage_index, ((stage_label, opponent_type), stage_total) in enumerate(
        zip(STAGES, stage_steps)
    ):
        logger.info("=== %s (%d timesteps) ===", stage_label, stage_total)
        stage_seed = args.seed + (stage_index * 100)

        env = create_env(
            n_envs=args.n_envs,
            reward_mode=args.reward_mode,
            opponent_type=opponent_type,
            seed=stage_seed,
            use_subproc=True,
        )
        eval_env = create_env(
            n_envs=1,
            reward_mode=args.reward_mode,
            opponent_type=opponent_type,
            seed=stage_seed + 10_000,
            use_subproc=False,
        )

        best_dir = (
            PROJECT_ROOT / "models" / "best_match_runs" / run_id / f"stage{stage_index + 1}" / "best"
        )
        best_dir.mkdir(parents=True, exist_ok=True)

        callbacks: list[BaseCallback] = [AirHockeyMetricsCallback()]
        if not args.no_eval:
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path=str(best_dir),
                eval_freq=max(EVAL_INTERVAL_TIMESTEPS // max(env.num_envs, 1), 1),
                n_eval_episodes=15,
                deterministic=True,
                verbose=1,
            )
            callbacks.append(eval_callback)

        stage_init_lr = stage_lrs[stage_index]
        lr_schedule = linear_schedule(stage_init_lr, 1e-5)

        if model is None:
            # Stage 1: Build model fresh or warm-start weights
            if args.baseline:
                baseline_path = Path(args.baseline).expanduser()
                if not baseline_path.is_absolute():
                    baseline_path = PROJECT_ROOT / baseline_path
                if baseline_path.is_file():
                    try:
                        model = SAC.load(str(baseline_path), env=env, device=device)
                        model.tensorboard_log = str(log_dir)
                        logger.info("Warm-started stage 1 from %s", baseline_path)
                    except Exception as exc:
                        logger.warning("Could not warm-start from %s (%s); training fresh", baseline_path, exc)

            if model is None:
                model = SAC(
                    "MlpPolicy",
                    env,
                    learning_rate=lr_schedule,
                    batch_size=256,
                    gamma=0.99,
                    tau=0.005,  # 0.005 is standard and more responsive than 0.001
                    buffer_size=args.buffer_size,
                    learning_starts=10_000,
                    gradient_steps=args.n_envs,  # Ensures 1:1 UTD ratio with vectorized envs
                    ent_coef="auto",
                    verbose=0,
                    device=device,
                    tensorboard_log=str(log_dir),
                )
        else:
            # Transitioning to new stage: preserve weights and handle buffer
            model.set_env(env)
            model.learning_rate = lr_schedule
            model._setup_lr_schedule()

            # CRITICAL FIX: Disable random exploratory actions in subsequent stages
            model.learning_starts = 0

            if not args.keep_buffer_between_stages:
                logger.info("Resetting replay buffer for stage: '%s'", opponent_type)
                model.replay_buffer.reset()
            else:
                logger.info("Retaining %d transitions in replay buffer", model.replay_buffer.size())

        try:
            model.learn(
                total_timesteps=stage_total,
                reset_num_timesteps=True,
                tb_log_name=f"SAC_{args.reward_mode}_stage{stage_index + 1}",
                callback=CallbackList(callbacks),
                progress_bar=False,
            )
        finally:
            env.close()
            eval_env.close()

        # Checkpoints
        stage_output = (
            output_path.with_name(f"{output_path.stem}_stage{stage_index + 1}.zip")
            if stage_index < len(STAGES) - 1
            else output_path
        )
        best_checkpoint = best_dir / "best_model.zip"

        if best_checkpoint.is_file():
            shutil.copy2(best_checkpoint, stage_output)
            logger.info("Saved best stage-%d checkpoint to %s", stage_index + 1, stage_output)
            
            # CRITICAL FIX: Load weights into the active instance without re-instantiating model
            # This protects replay buffer persistence when --keep-buffer-between-stages is active
            if stage_index < len(STAGES) - 1:
                model.set_parameters(str(stage_output))
        else:
            stage_output.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(stage_output))
            logger.info("Saved final stage-%d model to %s", stage_index + 1, stage_output)

    if not args.no_eval:
        logger.info("Evaluating final model vs complex opponent...")
        _, summary = evaluate_model(
            output_path,
            episodes=50,
            reward_mode=args.reward_mode,
            seed=args.seed + 99_999,
            opponent_type="complex",
        )
        logger.info("Final evaluation: %s", summary)


if __name__ == "__main__":
    main()