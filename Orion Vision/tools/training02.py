"""Train a staged SAC puck defender: static alignment, then moving puck blocks."""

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

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from ai.defense_env import MovingPuckDefenseEnv, StaticPuckDefenseEnv
from ai.sac_controller import get_torch_runtime

STAGES = (
    ("static_alignment", StaticPuckDefenseEnv, 0.25),
    ("moving_puck_defense", MovingPuckDefenseEnv, 0.75),
)
logger = logging.getLogger("training02")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--buffer-size", type=int, default=300_000)
    parser.add_argument("--output", default="models/defense_sac.zip")
    parser.add_argument("--log-dir", default="training_logs/defense_sac")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init", default=None,
                        help="Checkpoint to warm-start stage 1 from (e.g. models/puck_x_alignment_sac.zip)")
    parser.add_argument("--no-eval", action="store_true")
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    if args.total_timesteps < 2 or args.n_envs < 1:
        raise ValueError("total-timesteps must be at least 2 and n-envs at least 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch = get_torch_runtime()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Training on %s", device)

    output_path = resolve_path(args.output)
    log_dir = resolve_path(args.log_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    run_dir = PROJECT_ROOT / "models" / "defense_sac_runs" / str(time.time_ns())
    stage_steps = [int(args.total_timesteps * weight) for _, _, weight in STAGES]
    stage_steps[-1] += args.total_timesteps - sum(stage_steps)
    previous_checkpoint: Path | None = None
    if args.init:
        previous_checkpoint = resolve_path(args.init)
        if not previous_checkpoint.is_file():
            raise FileNotFoundError(f"--init checkpoint not found: {previous_checkpoint}")
        logger.info("Warm-starting stage 1 from %s", previous_checkpoint)
    model: SAC | None = None

    for index, ((stage_name, env_class, _weight), timesteps) in enumerate(zip(STAGES, stage_steps)):
        logger.info("Stage %d/%d: %s (%d steps)", index + 1, len(STAGES), stage_name, timesteps)
        seed = args.seed + index * 10_000
        vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
        try:
            env = make_vec_env(env_class, n_envs=args.n_envs, seed=seed, vec_env_cls=vec_cls)
        except Exception as exc:
            if vec_cls is not SubprocVecEnv:
                raise
            logger.warning("SubprocVecEnv failed (%s); using DummyVecEnv", exc)
            env = make_vec_env(env_class, n_envs=args.n_envs, seed=seed, vec_env_cls=DummyVecEnv)
        eval_env = env_class(seed=seed + 99)
        best_dir = run_dir / stage_name / "best"
        eval_log_dir = run_dir / stage_name / "eval"
        best_dir.mkdir(parents=True, exist_ok=True)
        eval_log_dir.mkdir(parents=True, exist_ok=True)
        callbacks = []
        if not args.no_eval:
            callbacks.append(EvalCallback(
                eval_env,
                best_model_save_path=str(best_dir),
                log_path=str(eval_log_dir),
                eval_freq=max(50_000 // args.n_envs, 1),
                n_eval_episodes=10,
                deterministic=True,
                verbose=1,
            ))
        try:
            if previous_checkpoint is None:
                model = SAC(
                    "MlpPolicy", env,
                    learning_rate=args.learning_rate,
                    buffer_size=args.buffer_size,
                    learning_starts=min(10_000, max(1, timesteps // 10)),
                    batch_size=256,
                    gamma=0.99,
                    tau=0.005,
                    gradient_steps=args.n_envs,
                    ent_coef="auto",
                    verbose=0,
                    device=device,
                    tensorboard_log=str(log_dir),
                    seed=seed,
                )
            else:
                # Load the selected policy and start this phase with a fresh
                # replay buffer because the puck dynamics changed.
                model = SAC.load(str(previous_checkpoint), env=env, device=device)
                # lower LR for fine-tuning: constant schedule + update optimizers directly
                from stable_baselines3.common.utils import FloatSchedule
                stage_lr = args.learning_rate * (0.5 if index else 1.0)
                model.lr_schedule = FloatSchedule(lambda _: stage_lr)
                model.learning_rate = stage_lr
                for optimizer in (model.policy.actor.optimizer, model.policy.critic.optimizer):
                    for group in optimizer.param_groups:
                        group["lr"] = stage_lr
                model.learning_starts = 0
                model.tensorboard_log = str(log_dir)
                model.replay_buffer.reset()
            model.learn(
                total_timesteps=timesteps,
                reset_num_timesteps=False,
                tb_log_name=f"SAC_defense_stage{index + 1}_{stage_name}",
                callback=callbacks or None,
                progress_bar=False,
            )
        finally:
            env.close()
            eval_env.close()

        stage_output = output_path.with_name(
            f"{output_path.stem}_stage{index + 1}_{stage_name}.zip"
        )
        best_checkpoint = best_dir / "best_model.zip"
        if best_checkpoint.is_file():
            shutil.copy2(best_checkpoint, stage_output)
            previous_checkpoint = best_checkpoint
        else:
            assert model is not None
            model.save(str(stage_output.with_suffix("")))
            previous_checkpoint = stage_output
        logger.info("Saved stage checkpoint: %s", stage_output)

    assert model is not None
    model.save(str(output_path.with_suffix("")))
    logger.info("Saved final model: %s", output_path)


if __name__ == "__main__":
    main()
