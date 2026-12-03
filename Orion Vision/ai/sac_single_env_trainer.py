"""Reusable trainer worker for standalone SAC environments."""

from __future__ import annotations

import logging
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from ai.sac_controller import get_torch_runtime
from ai.puck_x_alignment_env import PuckXAlignmentEnv

logger = logging.getLogger(__name__)
EVAL_INTERVAL_TIMESTEPS = 50_000


class SACSingleEnvTrainerWorker(QThread):
    """Train one SAC environment, optionally starting from a baseline model."""

    ENV_CLASS = PuckXAlignmentEnv
    TASK_NAME = "single_env"
    TASK_LABEL = "single-env"
    ACTION_PROFILE = "default"
    RUN_SUBDIRECTORY = "single_env_runs"

    progress_changed = pyqtSignal(int, int)
    metrics_updated = pyqtSignal(float, float, float)
    model_saved = pyqtSignal(str)
    observation_updated = pyqtSignal(object)
    status_changed = pyqtSignal(str)
    training_error = pyqtSignal(str)

    def __init__(
        self,
        total_timesteps: int = 500_000,
        learning_rate: float = 3e-4,
        buffer_size: int = 200_000,
        output_path: str | Path = "models/single_env_sac.zip",
        baseline_path: str | Path | None = None,
        n_envs: int = 4,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if total_timesteps < 1:
            raise ValueError("total_timesteps must be at least 1")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be greater than zero")
        if buffer_size < 1:
            raise ValueError("buffer_size must be at least 1")
        if n_envs < 1:
            raise ValueError("n_envs must be at least 1")
        self.total_timesteps = int(total_timesteps)
        self.learning_rate = float(learning_rate)
        self.buffer_size = int(buffer_size)
        self.n_envs = int(n_envs)
        self.output_path = Path(output_path).expanduser()
        self.baseline_path = Path(baseline_path).expanduser() if baseline_path else None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._model: Any | None = None
        self._env = None

    def pause_training(self) -> None:
        self._pause_event.set()
        self.status_changed.emit(f"{self.TASK_LABEL} training paused")

    def resume_training(self) -> None:
        self._pause_event.clear()
        self.status_changed.emit(f"{self.TASK_LABEL} training running")

    def stop_training(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()

    def run(self) -> None:
        eval_env = None
        try:
            torch = get_torch_runtime()
            from stable_baselines3 import SAC

            project_root = Path(__file__).resolve().parents[1]
            output_path = self.output_path
            if not output_path.is_absolute():
                output_path = project_root / output_path
            if output_path.suffix.lower() != ".zip":
                output_path = output_path.with_suffix(".zip")
            if self.baseline_path is not None:
                if not self.baseline_path.is_file():
                    raise FileNotFoundError(f"Baseline SAC model not found: {self.baseline_path}")
                if self.baseline_path.resolve() == output_path.resolve():
                    raise ValueError(
                        "Choose a different output path so training does not overwrite its baseline model"
                    )

            run_id = str(time.time_ns())
            run_dir = project_root / "models" / self.RUN_SUBDIRECTORY / run_id
            best_dir = run_dir / "best"
            eval_log_dir = run_dir / "eval"
            best_dir.mkdir(parents=True, exist_ok=True)
            eval_log_dir.mkdir(parents=True, exist_ok=True)

            if self.n_envs > 1:
                try:
                    self._env = make_vec_env(
                        self.ENV_CLASS,
                        n_envs=self.n_envs,
                        vec_env_cls=SubprocVecEnv,
                    )
                except Exception as exc:
                    logger.warning(
                        "Subprocess envs failed; using sequential envs instead (%s)", exc
                    )
                    self._env = make_vec_env(self.ENV_CLASS, n_envs=self.n_envs)
            else:
                self._env = make_vec_env(self.ENV_CLASS, n_envs=1)
            eval_env = self.ENV_CLASS(seed=int(run_id) % (2**31 - 1))

            worker = self

            class DashboardCallback(BaseCallback):
                def __init__(self) -> None:
                    super().__init__(verbose=0)
                    self.started_at = time.perf_counter()
                    self.last_metrics_at = self.started_at

                def _on_step(self) -> bool:
                    if worker._stop_event.is_set():
                        return False
                    while worker._pause_event.is_set() and not worker._stop_event.is_set():
                        time.sleep(0.05)
                    if worker._stop_event.is_set():
                        return False

                    worker.progress_changed.emit(
                        min(int(self.num_timesteps), worker.total_timesteps),
                        worker.total_timesteps,
                    )
                    if self.n_calls % 5 == 0 and worker._env is not None:
                        try:
                            observations = worker._env.get_attr("observation")
                            if observations:
                                worker.observation_updated.emit(observations[0])
                        except Exception:
                            logger.debug("Could not forward SAC training preview", exc_info=True)

                    now = time.perf_counter()
                    if now - self.last_metrics_at >= 0.5:
                        episode_rewards = getattr(self.model, "ep_info_buffer", [])
                        mean_reward = (
                            float(np.mean([item["r"] for item in episode_rewards]))
                            if episode_rewards else 0.0
                        )
                        fps = float(self.num_timesteps / max(now - self.started_at, 1e-6))
                        values = getattr(self.model.logger, "name_to_value", {})
                        loss = float(values.get("train/critic_loss", 0.0))
                        worker.metrics_updated.emit(mean_reward, fps, loss)
                        self.last_metrics_at = now
                    return True

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.status_changed.emit(f"Training running on {device} ({self.TASK_LABEL} SAC)")
            if self.baseline_path is not None:
                self._model = SAC.load(str(self.baseline_path), device=device)
                if self._model.observation_space.shape != self._env.observation_space.shape:
                    raise ValueError(
                        f"Baseline model observation shape does not match {self.TASK_LABEL} training: "
                        f"model {self._model.observation_space.shape}, "
                        f"environment {self._env.observation_space.shape}"
                    )
                if self._model.action_space.shape != self._env.action_space.shape:
                    raise ValueError(
                        f"Baseline model action shape does not match {self.TASK_LABEL} training: "
                        f"model {self._model.action_space.shape}, "
                        f"environment {self._env.action_space.shape}"
                    )
                self._model.set_env(self._env)
                self._model.tensorboard_log = str(
                    project_root / "sac_air_hockey_tensorboard"
                )
            else:
                self._model = SAC(
                    "MlpPolicy",
                    self._env,
                    learning_rate=self.learning_rate,
                    batch_size=256,
                    gamma=0.99,
                    tau=0.005,
                    buffer_size=self.buffer_size,
                    learning_starts=min(10_000, max(1, self.total_timesteps // 10)),
                    ent_coef="auto",
                    verbose=0,
                    device=device,
                    tensorboard_log=str(project_root / "sac_air_hockey_tensorboard"),
                )
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path=str(best_dir),
                log_path=str(eval_log_dir),
                eval_freq=max(EVAL_INTERVAL_TIMESTEPS // self.n_envs, 1),
                n_eval_episodes=5,
                deterministic=True,
                render=False,
                verbose=1,
            )
            try:
                self._model.learn(
                    total_timesteps=self.total_timesteps,
                    callback=CallbackList([DashboardCallback(), eval_callback]),
                    tb_log_name=f"SAC_{self.TASK_NAME}",
                    progress_bar=False,
                )
            finally:
                eval_env.close()
                eval_env = None
                self._env.close()
                self._env = None

            best_checkpoint = best_dir / "best_model.zip"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if best_checkpoint.is_file():
                shutil.copy2(best_checkpoint, output_path)
            else:
                self._model.save(str(output_path.with_suffix("")))
            output_path.with_suffix(".control.json").write_text(
                json.dumps(
                    {
                        "action_profile": self.ACTION_PROFILE,
                        "profile_version": 1,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            self.model_saved.emit(str(output_path))
            self.status_changed.emit(
                f"{self.TASK_LABEL} training stopped and model saved"
                if self._stop_event.is_set()
                else f"{self.TASK_LABEL} training complete"
            )
            self.progress_changed.emit(
                min(int(self._model.num_timesteps), self.total_timesteps),
                self.total_timesteps,
            )
        except Exception as exc:
            logger.exception("%s SAC training failed", self.TASK_LABEL)
            self.training_error.emit(f"{self.TASK_LABEL} training failed: {type(exc).__name__}: {exc}")
            self.status_changed.emit(f"{self.TASK_LABEL} training failed")
            if eval_env is not None:
                eval_env.close()
            if self._env is not None:
                self._env.close()
                self._env = None


class SACPuckXAlignmentTrainerWorker(SACSingleEnvTrainerWorker):
    """Train an SAC policy to align physical X with the puck while holding Y."""

    ENV_CLASS = PuckXAlignmentEnv
    TASK_NAME = "puck_x_alignment"
    TASK_LABEL = "puck-X alignment"
    ACTION_PROFILE = "puck_x_alignment_500mm_s"
    RUN_SUBDIRECTORY = "puck_x_alignment_runs"

    def __init__(
        self,
        total_timesteps: int = 500_000,
        learning_rate: float = 3e-4,
        buffer_size: int = 200_000,
        output_path: str | Path = "models/puck_x_alignment_sac.zip",
        n_envs: int = 4,
        parent=None,
    ) -> None:
        super().__init__(
            total_timesteps=total_timesteps,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            output_path=output_path,
            n_envs=n_envs,
            parent=parent,
        )


