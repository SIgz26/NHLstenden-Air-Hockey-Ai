"""Standalone SAC trainer for learning hard, goal-directed puck hits."""

from __future__ import annotations

from pathlib import Path

from ai.sac_skill_envs import DirectedHitEnv
from ai.sac_single_env_trainer import SACSingleEnvTrainerWorker


class SACPuckHitTrainerWorker(SACSingleEnvTrainerWorker):
    """Train a policy to strike the puck hard toward the opponent's goal."""

    ENV_CLASS = DirectedHitEnv
    TASK_NAME = "puck_hit"
    TASK_LABEL = "puck hit"
    ACTION_PROFILE = "staged_hockey_500mm_s"
    RUN_SUBDIRECTORY = "puck_hit_runs"

    def __init__(
        self,
        total_timesteps: int = 500_000,
        learning_rate: float = 3e-4,
        buffer_size: int = 200_000,
        output_path: str | Path = "models/puck_hit_sac.zip",
        baseline_path: str | Path | None = None,
        n_envs: int = 4,
        parent=None,
    ) -> None:
        super().__init__(
            total_timesteps=total_timesteps,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            output_path=output_path,
            baseline_path=baseline_path,
            n_envs=n_envs,
            parent=parent,
        )
