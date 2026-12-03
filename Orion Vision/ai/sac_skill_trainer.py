"""Sequential SAC trainer that saves the best checkpoint from every skill."""

from __future__ import annotations

import json
import logging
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

from ai.puck_x_alignment_env import MovingPuckXAlignmentEnv, PuckXAlignmentEnv
from ai.sac_controller import get_torch_runtime

logger = logging.getLogger(__name__)
EVAL_INTERVAL_TIMESTEPS = 50_000


class SACSkillTrainerWorker(QThread):
    """Train puck alignment first, then track a moving puck."""

    progress_changed = pyqtSignal(int, int)
    metrics_updated = pyqtSignal(float, float, float)
    model_saved = pyqtSignal(str)
    observation_updated = pyqtSignal(object)
    status_changed = pyqtSignal(str)
    stage_changed = pyqtSignal(str)
    training_error = pyqtSignal(str)

    STAGES = (
        ("Stage 1: Puck X alignment", PuckXAlignmentEnv, "puck_x_alignment_500mm_s"),
        ("Stage 2: Moving puck X alignment", MovingPuckXAlignmentEnv, "puck_x_alignment_500mm_s"),
    )
    STAGE_WEIGHTS = (0.20, 0.80)

    def __init__(
        self,
        total_timesteps: int = 500_000,
        learning_rate: float = 3e-4,
        buffer_size: int = 200_000,
        output_path: str | Path = "models/staged_sac_skills.zip",
        baseline_path: str | Path | None = None,
        baseline_stage: int = 1,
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
        if baseline_stage not in (1, 2):
            raise ValueError("baseline_stage must be 1 or 2")
        if baseline_path is not None and not str(baseline_path).strip():
            baseline_path = None
        self.total_timesteps = int(total_timesteps)
        self.learning_rate = float(learning_rate)
        self.buffer_size = int(buffer_size)
        self.n_envs = int(n_envs)
        self.output_path = Path(output_path).expanduser()
        self.baseline_path = Path(baseline_path).expanduser() if baseline_path else None
        self.baseline_stage = int(baseline_stage)
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._model: Any | None = None
        self._env = None

    def pause_training(self) -> None:
        self._pause_event.set()
        self.status_changed.emit("Staged SAC training paused")

    def resume_training(self) -> None:
        self._pause_event.clear()
        self.status_changed.emit("Staged SAC training running")

    def stop_training(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()

    def run(self) -> None:
        try:
            torch = get_torch_runtime()
            from stable_baselines3 import SAC

            project_root = Path(__file__).resolve().parents[1]
            output_path = self.output_path
            if not output_path.is_absolute():
                output_path = project_root / output_path
            if output_path.suffix.lower() != ".zip":
                output_path = output_path.with_suffix(".zip")
            output_path.parent.mkdir(parents=True, exist_ok=True)

            run_id = str(time.time_ns())
            run_dir = project_root / "models" / "sac_skill_runs" / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            first_stage_index = self.baseline_stage - 1 if self.baseline_path else 0
            active_stage_indices = list(range(first_stage_index, len(self.STAGES)))
            active_weights = [self.STAGE_WEIGHTS[index] for index in active_stage_indices]
            weight_total = sum(active_weights)
            stage_steps = {
                index: int(self.total_timesteps * weight / weight_total)
                for index, weight in zip(active_stage_indices, active_weights)
            }
            last_active_stage = active_stage_indices[-1]
            stage_steps[last_active_stage] += self.total_timesteps - sum(stage_steps.values())

            if torch.cuda.is_available():
                device = "cuda"
                device_label = f"CUDA: {torch.cuda.get_device_name(0)}"
            else:
                device = "cpu"
                device_label = "CPU (CUDA unavailable)"
            self.status_changed.emit(f"Training running on {device_label} (staged SAC)")
            logger.info("Staged SAC training device: %s", device_label)

            previous_best: Path | None = self.baseline_path
            completed_steps = 0
            started_at = time.perf_counter()

            for stage_index in active_stage_indices:
                stage_label, env_class, action_profile = self.STAGES[stage_index]
                stage_total = stage_steps[stage_index]
                if self._stop_event.is_set():
                    break
                self.stage_changed.emit(stage_label)
                self.status_changed.emit(f"{stage_label} running on {device_label}")
                if self.n_envs > 1:
                    try:
                        self._env = make_vec_env(
                            env_class,
                            n_envs=self.n_envs,
                            vec_env_cls=SubprocVecEnv,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Subprocess skill envs failed; using sequential envs instead (%s)",
                            exc,
                        )
                        self._env = make_vec_env(env_class, n_envs=self.n_envs)
                else:
                    self._env = make_vec_env(env_class, n_envs=1)
                eval_env = env_class(seed=(int(run_id) + stage_index + 1) % (2**31 - 1))
                best_dir = run_dir / f"stage{stage_index + 1}" / "best"
                eval_log_dir = run_dir / f"stage{stage_index + 1}" / "eval"
                best_dir.mkdir(parents=True, exist_ok=True)
                eval_log_dir.mkdir(parents=True, exist_ok=True)
                stage_start = 0
                stage_elapsed_start = time.perf_counter()

                if previous_best is None:
                    self._model = SAC(
                        "MlpPolicy",
                        self._env,
                        learning_rate=self.learning_rate,
                        batch_size=256,
                        gamma=0.99,
                        tau=0.005,
                        buffer_size=self.buffer_size,
                        learning_starts=min(10_000, max(1, stage_total // 10)),
                        ent_coef="auto",
                        verbose=0,
                        device=device,
                        tensorboard_log=str(project_root / "sac_air_hockey_tensorboard"),
                    )
                else:
                    # Checkpoints seed a phase with policy weights and a fresh
                    # replay buffer. Validate the spaces before attaching the env.
                    self._model = SAC.load(str(previous_best), device=device)
                    if self._model.observation_space.shape != self._env.observation_space.shape:
                        raise ValueError(
                            "Baseline model observation shape does not match staged SAC "
                            f"training: model {self._model.observation_space.shape}, "
                            f"environment {self._env.observation_space.shape}"
                        )
                    if self._model.action_space.shape != self._env.action_space.shape:
                        raise ValueError(
                            "Baseline model action shape does not match staged SAC "
                            f"training: model {self._model.action_space.shape}, "
                            f"environment {self._env.action_space.shape}"
                        )
                    self._model.set_env(self._env)
                    self._model.tensorboard_log = str(
                        project_root / "sac_air_hockey_tensorboard"
                    )
                stage_start = int(self._model.num_timesteps)
                worker = self

                class DashboardCallback(BaseCallback):
                    def __init__(self) -> None:
                        super().__init__(verbose=0)
                        self.last_metrics_at = time.perf_counter()

                    def _on_step(self) -> bool:
                        if worker._stop_event.is_set():
                            return False
                        while worker._pause_event.is_set() and not worker._stop_event.is_set():
                            time.sleep(0.05)
                        if worker._stop_event.is_set():
                            return False

                        stage_progress = max(0, int(self.num_timesteps) - stage_start)
                        worker.progress_changed.emit(
                            min(completed_steps + stage_progress, worker.total_timesteps),
                            worker.total_timesteps,
                        )
                        if self.n_calls % 5 == 0 and worker._env is not None:
                            try:
                                observations = worker._env.get_attr("observation")
                                if observations:
                                    worker.observation_updated.emit(observations[0])
                            except Exception:
                                logger.debug("Could not forward staged SAC preview", exc_info=True)

                        now = time.perf_counter()
                        if now - self.last_metrics_at >= 0.5:
                            ep_rewards = getattr(self.model, "ep_info_buffer", [])
                            mean_reward = (
                                float(np.mean([entry["r"] for entry in ep_rewards]))
                                if ep_rewards else 0.0
                            )
                            fps = float(self.num_timesteps / max(now - started_at, 1e-6))
                            values = getattr(self.model.logger, "name_to_value", {})
                            loss = float(values.get("train/critic_loss", 0.0))
                            worker.metrics_updated.emit(mean_reward, fps, loss)
                            self.last_metrics_at = now
                        return True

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
                        total_timesteps=stage_total,
                        reset_num_timesteps=False,
                        tb_log_name=f"SAC_skill_stage{stage_index + 1}",
                        callback=CallbackList([DashboardCallback(), eval_callback]),
                        progress_bar=False,
                    )
                finally:
                    eval_env.close()
                    self._env.close()
                    self._env = None

                completed_steps += max(
                    0, int(self._model.num_timesteps) - stage_start
                )
                best_checkpoint = best_dir / "best_model.zip"
                stage_suffix = ("alignment", "moving_puck_alignment")[stage_index]
                stage_output = output_path.with_name(
                    f"{output_path.stem}_stage{stage_index + 1}_{stage_suffix}.zip"
                )
                if best_checkpoint.is_file():
                    shutil.copy2(best_checkpoint, stage_output)
                    previous_best = best_checkpoint
                else:
                    self._model.save(str(stage_output.with_suffix("")))
                    previous_best = stage_output
                stage_output.with_suffix(".control.json").write_text(
                    json.dumps(
                        {"action_profile": action_profile, "profile_version": 1},
                        indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )
                self.model_saved.emit(str(stage_output))
                self.progress_changed.emit(
                    min(completed_steps, self.total_timesteps), self.total_timesteps
                )
                logger.info(
                    "%s finished in %.1f s; saved checkpoint %s",
                    stage_label,
                    time.perf_counter() - stage_elapsed_start,
                    stage_output,
                )

            self.status_changed.emit(
                "Staged SAC training stopped; completed phase checkpoints saved"
                if self._stop_event.is_set()
                else f"Staged SAC training complete on {device_label}"
            )
        except Exception as exc:
            logger.exception("Staged SAC training failed")
            self.training_error.emit(
                f"Staged SAC training failed: {type(exc).__name__}: {exc}"
            )
            self.status_changed.emit("Staged SAC training failed")
            if self._env is not None:
                self._env.close()
                self._env = None
