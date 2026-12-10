"""Three-stage PPO curriculum for the Air Hockey training environment with Early Stopping."""

from __future__ import annotations

import logging
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    EvalCallback,
    StopTrainingOnNoModelImprovement,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from ai.air_hockey_env import AirHockeyGymEnv

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]

try:
    import tensorboard  # noqa: F401
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

TENSORBOARD_LOG = str(ROOT_DIR / "sac_air_hockey_tensorboard") if TENSORBOARD_AVAILABLE else None


def make_env(
    opponent_type: str,
    seed: int = 0,
    reward_mode: str = "aggressive",
    opponent_speed_scale: float = 1.0,
):
    """Build a monitored single-agent env for a curriculum stage."""

    def _factory():
        env = AirHockeyGymEnv(
            max_episode_steps=1000,
            seed=seed,
            reward_mode=reward_mode,
            opponent_type=opponent_type,
            opponent_speed_scale=opponent_speed_scale,
        )
        log_dir = ROOT_DIR / "training_logs" / opponent_type
        log_dir.mkdir(parents=True, exist_ok=True)
        return Monitor(env, filename=str(log_dir / f"{opponent_type}_{seed}"), allow_early_resets=True)

    return DummyVecEnv([_factory])


def train_stage(
    opponent_type: str,
    total_timesteps: int,
    save_name: str | Path,
    previous_model_path: str | None = None,
    stage_name: str = "stage",
    seed: int = 0,
    reward_mode: str = "aggressive",
    callback=None,
    eval_freq: int = 10_000,
    eval_episodes: int = 10,
    early_stop_patience: int | None = 6,
    opponent_speed_scale: float = 1.0,
):
    """Train or continue PPO for one curriculum stage with Best Model Saving and Early Stopping."""
    env = make_env(opponent_type=opponent_type, seed=seed, reward_mode=reward_mode, opponent_speed_scale=opponent_speed_scale)
    eval_env = make_env(opponent_type=opponent_type, seed=seed + 1000, reward_mode=reward_mode, opponent_speed_scale=opponent_speed_scale)

    model_path = Path(save_name).expanduser()
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    best_model_dir = model_path.parent / f"best_{model_path.stem}"
    best_model_dir.mkdir(parents=True, exist_ok=True)

    model = None
    expected_observation_shape = env.observation_space.shape
    if previous_model_path and Path(previous_model_path).exists():
        checkpoint_path = Path(previous_model_path)
        try:
            candidate = PPO.load(str(checkpoint_path), device="auto")
            candidate_shape = getattr(candidate.observation_space, "shape", None)
            if candidate_shape != expected_observation_shape:
                logger.warning(
                    "Ignoring incompatible PPO checkpoint %s: observation shape %s, expected %s",
                    checkpoint_path,
                    candidate_shape,
                    expected_observation_shape,
                )
            else:
                candidate.set_env(env)
                candidate.tensorboard_log = TENSORBOARD_LOG
                model = candidate
        except Exception:
            logger.exception("Could not load compatible PPO checkpoint %s; starting a fresh model", checkpoint_path)

    if model is None:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=2048,
            batch_size=64,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=1,
            tensorboard_log=TENSORBOARD_LOG,
            device="auto",
        )

    callbacks = []
    if callback is not None:
        callbacks.append(callback)

    # Early stop callback wanneer het model niet meer verbetert
    stop_callback = None
    if early_stop_patience is not None and early_stop_patience > 0:
        stop_callback = StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=early_stop_patience,
            min_evals=3,
            verbose=1,
        )

    # EvalCallback evalueert periodiek en slaat best_model.zip op
    eval_callback = EvalCallback(
        eval_env,
        callback_after_eval=stop_callback,
        best_model_save_path=str(best_model_dir),
        eval_freq=max(1, eval_freq),
        n_eval_episodes=eval_episodes,
        deterministic=True,
        render=False,
        verbose=1,
    )
    callbacks.append(eval_callback)

    try:
        try:
            model.learn(
                total_timesteps=total_timesteps,
                reset_num_timesteps=False,
                tb_log_name=stage_name,
                callback=CallbackList(callbacks),
            )
        except Exception:
            logger.exception("PPO training failed for stage %s", stage_name)
            raise

        # Laad het best presterende model op in plaats van het (mogelijk gedegradeerde) laatste model
        best_checkpoint = best_model_dir / "best_model.zip"
        if best_checkpoint.is_file():
            logger.info("[%s] Restoring best evaluated checkpoint from %s", stage_name, best_checkpoint)
            model = PPO.load(str(best_checkpoint), env=env)
            model.set_env(env)

        model.save(str(model_path))
    finally:
        env.close()
        eval_env.close()

    return model


def main():
    stage1_path = ROOT_DIR / "stage1_ppo.zip"
    stage2_path = ROOT_DIR / "stage2_ppo.zip"
    final_path = ROOT_DIR / "final_curriculum_ppo.zip"

    stage1_model = train_stage(
        opponent_type="none",
        total_timesteps=300_000,
        save_name="stage1_ppo.zip",
        stage_name="Stage1_Puck_Raken",
        seed=42,
    )
    stage1_model.save(str(stage1_path))

    stage2_model = train_stage(
        opponent_type="static",
        total_timesteps=300_000,
        save_name="stage2_ppo.zip",
        previous_model_path=str(stage1_path),
        stage_name="Stage2_Static_Opponent",
        seed=42,
        reward_mode="defensive",
    )
    stage2_model.save(str(stage2_path))

    final_model = train_stage(
        opponent_type="complex",
        total_timesteps=500_000,
        save_name="final_curriculum_ppo.zip",
        previous_model_path=str(stage2_path),
        stage_name="Stage3_Complex_Opponent",
        seed=42,
        reward_mode="defensive",
    )
    final_model.save(str(final_path))


if __name__ == "__main__":
    main()
