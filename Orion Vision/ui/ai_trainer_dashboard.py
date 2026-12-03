"""PyQt dashboard for training an air-hockey SAC policy."""

from __future__ import annotations

import os
import subprocess
import sys
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ai.sac_single_env_trainer import SACPuckXAlignmentTrainerWorker
from ai.puck_hit_trainer import SACPuckHitTrainerWorker
from ai.sac_skill_trainer import SACSkillTrainerWorker
from ai.trainer_worker import PPOCurriculumWorker, SACTrainerWorker
from ui.widgets.digital_twin_widget import DigitalTwinWidget

try:
    import psutil
except ImportError:  # Keep the dashboard usable if dependencies have not been refreshed yet.
    psutil = None

TENSORBOARD_URL = "http://localhost:6006"
TENSORBOARD_LOG_DIR = Path(__file__).resolve().parents[1] / "sac_air_hockey_tensorboard"


class OrionTrainerDashboard(QWidget):
    """Configure, run, monitor, and save a background SAC training session."""

    def __init__(self, on_back_callback=None) -> None:
        super().__init__()
        self.on_back = on_back_callback
        self.trainer_worker: (
            SACTrainerWorker
            | SACPuckXAlignmentTrainerWorker
            | SACPuckHitTrainerWorker
            | SACSkillTrainerWorker
            | PPOCurriculumWorker
            | None
        ) = None
        self._sac_output_path = "models/trained_sac_model.zip"
        self._puck_alignment_output_path = "models/puck_x_alignment_sac.zip"
        self._hit_output_path = "models/puck_hit_sac.zip"
        self._staged_output_path = "models/staged_sac_skills.zip"
        self._baseline_model_path: str | None = None
        self._ppo_output_path = "models/final_curriculum_ppo.zip"
        self._cpu_root_process = None
        self._cpu_processes = {}
        self._logical_cpu_count = (psutil.cpu_count(logical=True) or 1) if psutil else 1
        self._cpu_timer = QTimer(self)
        self._cpu_timer.setInterval(1000)
        self._cpu_timer.timeout.connect(self._update_cpu_usage)
        self._build_ui()

    def _build_ui(self) -> None:
        self.setStyleSheet(
            "QWidget { background: #120d0b; color: #e9c89d; }"
            "QFrame#TrainerPanel { background: #17110f; border: 1px solid #503422; border-radius: 8px; }"
            "QPushButton { background: #1a1412; color: #f5d9b8; border: 1px solid #80512f; padding: 7px 12px; border-radius: 5px; }"
            "QPushButton:hover { background: #2a1e18; }"
            "QSpinBox, QDoubleSpinBox { background: #0c0a09; color: #f5d9b8; border: 1px solid #503422; padding: 4px; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(14)

        header = QHBoxLayout()
        if self.on_back is not None:
            self.btn_back = QPushButton("BACK TO MENU")
            self.btn_back.clicked.connect(self.on_back)
            header.addWidget(self.btn_back)
        title = QLabel("AI TRAINER // POLICY TRAINING")
        title.setStyleSheet("color: #d77d42; font-size: 18px; font-weight: bold;")
        header.addWidget(title)
        header.addStretch()
        root.addLayout(header)

        columns = QHBoxLayout()
        columns.setSpacing(14)
        root.addLayout(columns, stretch=1)

        controls = QFrame()
        controls.setObjectName("TrainerPanel")
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(16, 16, 16, 16)
        controls_layout.setSpacing(10)
        controls_layout.addWidget(self._section_title("HYPERPARAMETERS"))

        self.training_mode_selector = QComboBox()
        self.training_mode_selector.addItem("Single Model (SAC)", "sac")
        self.training_mode_selector.addItem("Puck X Alignment Test (SAC)", "puck_x_sac")
        self.training_mode_selector.addItem("Puck Hit Training (SAC)", "hit_sac")
        self.training_mode_selector.addItem("Staged SAC Skill Training", "staged_sac")
        self.training_mode_selector.addItem("Curriculum Training (PPO)", "ppo")
        self.training_mode_selector.currentIndexChanged.connect(self._on_training_mode_changed)
        controls_layout.addWidget(QLabel("Training Mode"))
        controls_layout.addWidget(self.training_mode_selector)
        self.mode_hint_label = QLabel()
        self.mode_hint_label.setWordWrap(True)
        controls_layout.addWidget(self.mode_hint_label)

        self.total_steps_input = QSpinBox()
        self.total_steps_input.setRange(100, 100_000_000)
        self.total_steps_input.setSingleStep(10_000)
        self.total_steps_input.setValue(500_000)
        self.total_steps_label = QLabel("Total Timesteps")
        controls_layout.addWidget(self.total_steps_label)
        controls_layout.addWidget(self.total_steps_input)

        self.parallel_envs_input = QSpinBox()
        self.parallel_envs_input.setRange(1, 32)
        self.parallel_envs_input.setSingleStep(1)
        self.parallel_envs_input.setValue(8)
        controls_layout.addWidget(QLabel("Parallel Environments (CPU processes)"))
        controls_layout.addWidget(self.parallel_envs_input)

        self.learning_rate_input = QDoubleSpinBox()
        self.learning_rate_input.setDecimals(6)
        self.learning_rate_input.setRange(0.000001, 1.0)
        self.learning_rate_input.setSingleStep(0.0001)
        self.learning_rate_input.setValue(0.0003)
        controls_layout.addWidget(QLabel("Learning Rate (SAC)"))
        controls_layout.addWidget(self.learning_rate_input)

        self.buffer_size_input = QSpinBox()
        self.buffer_size_input.setRange(1_000, 10_000_000)
        self.buffer_size_input.setSingleStep(10_000)
        self.buffer_size_input.setValue(100_000)
        controls_layout.addWidget(QLabel("Replay Buffer Size (SAC)"))
        controls_layout.addWidget(self.buffer_size_input)

        self.reward_mode_selector = QComboBox()
        self.reward_mode_selector.addItems(["aggressive", "balanced", "defensive"])
        self.reward_mode_selector.setCurrentText("aggressive")
        controls_layout.addWidget(QLabel("Reward Variant"))
        controls_layout.addWidget(self.reward_mode_selector)

        self.output_path_label = QLabel("models/trained_sac_model.zip")
        self.output_path_label.setWordWrap(True)
        self.btn_choose_output = QPushButton("CHOOSE MODEL OUTPUT")
        self.btn_choose_output.clicked.connect(self._choose_output_path)
        self.output_model_title = QLabel("Output Model")
        controls_layout.addWidget(self.output_model_title)
        controls_layout.addWidget(self.output_path_label)
        controls_layout.addWidget(self.btn_choose_output)

        self.baseline_title = QLabel("Baseline Model (optional)")
        self.baseline_path_label = QLabel("None — train from scratch")
        self.baseline_path_label.setWordWrap(True)
        self.btn_choose_baseline = QPushButton("CHOOSE BASELINE MODEL")
        self.btn_choose_baseline.clicked.connect(self._choose_baseline_path)
        self.btn_clear_baseline = QPushButton("CLEAR BASELINE")
        self.btn_clear_baseline.clicked.connect(self._clear_baseline_path)
        self.baseline_stage_selector = QComboBox()
        self.baseline_stage_selector.addItem("Continue from Stage 1: Puck alignment", 1)
        self.baseline_stage_selector.addItem("Continue from Stage 2: Moving puck", 2)
        self.baseline_stage_selector.setCurrentIndex(0)
        self.baseline_stage_label = QLabel("Resume at")
        for widget in (self.baseline_title, self.baseline_path_label,
                       self.btn_choose_baseline, self.btn_clear_baseline,
                       self.baseline_stage_label, self.baseline_stage_selector):
            controls_layout.addWidget(widget)

        self.btn_start = QPushButton("START TRAINING")
        self.btn_start.clicked.connect(self.start_training)
        self.btn_pause = QPushButton("PAUSE")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_stop_save = QPushButton("STOP & SAVE MODEL")
        self.btn_stop_save.setEnabled(False)
        self.btn_stop_save.clicked.connect(self.stop_and_save)
        self.btn_tensorboard = QPushButton("Open TensorBoard")
        self.btn_tensorboard.clicked.connect(self.open_tensorboard)
        controls_layout.addWidget(self.btn_start)
        controls_layout.addWidget(self.btn_pause)
        controls_layout.addWidget(self.btn_stop_save)
        controls_layout.addWidget(self.btn_tensorboard)
        controls_layout.addStretch()
        columns.addWidget(controls, stretch=1)

        monitor = QFrame()
        monitor.setObjectName("TrainerPanel")
        monitor_layout = QVBoxLayout(monitor)
        monitor_layout.setContentsMargins(16, 16, 16, 16)
        monitor_layout.setSpacing(10)
        monitor_layout.addWidget(self._section_title("LIVE TRAINING MONITOR"))

        self.progress_label = QLabel("0 / 0 steps")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        monitor_layout.addWidget(self.progress_label)
        monitor_layout.addWidget(self.progress_bar)

        metrics = QHBoxLayout()
        self.fps_label = QLabel("FPS: --")
        self.reward_label = QLabel("Mean reward: --")
        self.loss_label = QLabel("Critic loss: --")
        metrics.addWidget(self.fps_label)
        metrics.addWidget(self.reward_label)
        metrics.addWidget(self.loss_label)
        monitor_layout.addLayout(metrics)
        self.stage_label = QLabel("Current stage: --")
        monitor_layout.addWidget(self.stage_label)
        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        monitor_layout.addWidget(self.status_label)
        self.device_label = QLabel("Compute device: not started")
        self.device_label.setWordWrap(True)
        self.device_label.setStyleSheet("color: #c4d2cb;")
        monitor_layout.addWidget(self.device_label)
        self.cpu_usage_label = QLabel("Training CPU: not started")
        self.cpu_usage_label.setStyleSheet("color: #c4d2cb;")
        monitor_layout.addWidget(self.cpu_usage_label)

        monitor_layout.addWidget(self._section_title("SIMULATION PREVIEW"))
        self.preview_widget = DigitalTwinWidget(refresh_hz=30.0)
        self.preview_widget.setMinimumSize(360, 220)
        monitor_layout.addWidget(self.preview_widget, stretch=1)
        columns.addWidget(monitor, stretch=2)
        self._on_training_mode_changed()

    @staticmethod
    def _section_title(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("color: #d77d42; font-weight: bold;")
        return label

    def _choose_output_path(self) -> None:
        mode = self.training_mode_selector.currentData()
        is_ppo = mode == "ppo"
        is_puck_x = mode == "puck_x_sac"
        is_hit = mode == "hit_sac"
        is_staged = mode == "staged_sac"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save PPO curriculum model"
            if is_ppo
            else "Save puck-X alignment SAC model"
            if is_puck_x
            else "Save puck-hit SAC model"
            if is_hit
            else "Save staged SAC checkpoint prefix"
            if is_staged
            else "Save SAC model",
            str(Path(self.output_path_label.text())),
            "Stable-Baselines3 model (*.zip)",
        )
        if path:
            destination = Path(path)
            if destination.suffix.lower() != ".zip":
                destination = destination.with_suffix(".zip")
            if is_ppo:
                self._ppo_output_path = str(destination)
            elif is_puck_x:
                self._puck_alignment_output_path = str(destination)
            elif is_hit:
                self._hit_output_path = str(destination)
            elif is_staged:
                self._staged_output_path = str(destination)
            else:
                self._sac_output_path = str(destination)
            self.output_path_label.setText(str(destination))

    def _choose_baseline_path(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select trained SAC baseline",
            str(Path(self._baseline_model_path).parent)
            if self._baseline_model_path
            else str(Path(self._hit_output_path).parent),
            "Stable-Baselines3 model (*.zip)",
        )
        if path:
            self._baseline_model_path = str(Path(path))
            self.baseline_path_label.setText(self._baseline_model_path)
            self.btn_clear_baseline.setEnabled(True)

    def _clear_baseline_path(self) -> None:
        self._baseline_model_path = None
        self.baseline_path_label.setText("None — train from scratch")
        self.btn_clear_baseline.setEnabled(False)

    def start_training(self) -> None:
        """Start the selected training mode in its worker thread."""
        if self.trainer_worker is not None and self.trainer_worker.isRunning():
            return
        try:
            mode = self.training_mode_selector.currentData()
            if mode == "ppo":
                self.trainer_worker = PPOCurriculumWorker(
                    output_path=self.output_path_label.text(),
                    parent=self,
                )
                self.stage_label.setText("Current stage: waiting to start")
            elif mode == "puck_x_sac":
                self.trainer_worker = SACPuckXAlignmentTrainerWorker(
                    total_timesteps=self.total_steps_input.value(),
                    learning_rate=self.learning_rate_input.value(),
                    buffer_size=self.buffer_size_input.value(),
                    output_path=self.output_path_label.text(),
                    n_envs=self.parallel_envs_input.value(),
                    parent=self,
                )
                self.stage_label.setText("Current stage: align robot X with puck X")
            elif mode == "hit_sac":
                self.trainer_worker = SACPuckHitTrainerWorker(
                    total_timesteps=self.total_steps_input.value(),
                    learning_rate=self.learning_rate_input.value(),
                    buffer_size=self.buffer_size_input.value(),
                    output_path=self.output_path_label.text(),
                    baseline_path=self._baseline_model_path,
                    n_envs=self.parallel_envs_input.value(),
                    parent=self,
                )
                self.stage_label.setText("Current stage: hard, goal-directed puck hit")
            elif mode == "staged_sac":
                self.trainer_worker = SACSkillTrainerWorker(
                    total_timesteps=self.total_steps_input.value(),
                    learning_rate=self.learning_rate_input.value(),
                    buffer_size=self.buffer_size_input.value(),
                    output_path=self.output_path_label.text(),
                    baseline_path=self._baseline_model_path,
                    baseline_stage=self.baseline_stage_selector.currentData(),
                    n_envs=self.parallel_envs_input.value(),
                    parent=self,
                )
                first_stage = self.baseline_stage_selector.currentData() if self._baseline_model_path else 1
                self.stage_label.setText(
                    "Current stage: waiting for "
                    + ("moving puck alignment" if first_stage == 2 else "puck alignment")
                )
            else:
                self.trainer_worker = SACTrainerWorker(
                    total_timesteps=self.total_steps_input.value(),
                    learning_rate=self.learning_rate_input.value(),
                    buffer_size=self.buffer_size_input.value(),
                    output_path=self.output_path_label.text(),
                    reward_mode=self.reward_mode_selector.currentText(),
                    n_envs=self.parallel_envs_input.value(),
                    parent=self,
                )
                self.stage_label.setText("Current stage: Single Model (SAC)")
        except ValueError as exc:
            self.status_label.setText(str(exc))
            return

        worker = self.trainer_worker
        worker.progress_changed.connect(self._update_progress)
        worker.metrics_updated.connect(self._update_metrics)
        worker.model_saved.connect(self._on_model_saved)
        worker.observation_updated.connect(self.preview_widget.update_observation_vector)
        worker.status_changed.connect(self._on_training_status)
        if isinstance(worker, (PPOCurriculumWorker, SACSkillTrainerWorker)):
            worker.stage_changed.connect(self._on_stage_changed)
        worker.training_error.connect(self._on_training_error)
        worker.finished.connect(self._on_worker_finished)
        if isinstance(worker, PPOCurriculumWorker):
            self.device_label.setText("Compute device: Stable-Baselines3 auto-selection")
        else:
            self.device_label.setText("Compute device: checking CUDA...")
        self._set_training_controls(running=True)
        self._start_cpu_monitor()
        worker.start()

    def toggle_pause(self) -> None:
        """Pause or resume the active trainer."""
        worker = self.trainer_worker
        if worker is None or not worker.isRunning():
            return
        if worker._pause_event.is_set():
            worker.resume_training()
            self.btn_pause.setText("PAUSE")
        else:
            worker.pause_training()
            self.btn_pause.setText("RESUME")

    def stop_and_save(self) -> None:
        """Stop after the next training callback and save the model."""
        if self.trainer_worker is not None:
            self.status_label.setText("Stopping; saving model after current training step...")
            self.trainer_worker.stop_training()

    def open_tensorboard(self) -> None:
        """Launch TensorBoard for the shared training log directory if needed."""
        try:
            with urlopen(TENSORBOARD_URL, timeout=1):
                pass
        except (OSError, URLError):
            TENSORBOARD_LOG_DIR.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "tensorboard.main",
                        "--logdir",
                        str(TENSORBOARD_LOG_DIR),
                        "--port",
                        "6006",
                    ],
                    cwd=str(TENSORBOARD_LOG_DIR.parent),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError as launch_error:
                message = f"Could not start TensorBoard: {launch_error}"
                self.status_label.setText(message)
                QMessageBox.warning(self, "TensorBoard unavailable", message)
                return
            self.status_label.setText(f"Starting TensorBoard for {TENSORBOARD_LOG_DIR}")

        try:
            if not webbrowser.open(TENSORBOARD_URL):
                raise webbrowser.Error("No browser accepted the TensorBoard URL")
        except (webbrowser.Error, OSError) as exc:
            message = f"Could not open TensorBoard in a browser: {exc}"
            self.status_label.setText(message)
            QMessageBox.warning(self, "Could not open TensorBoard", message)

    def _set_training_controls(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_pause.setEnabled(running)
        self.btn_stop_save.setEnabled(running)
        self.total_steps_input.setEnabled(not running)
        self.learning_rate_input.setEnabled(not running)
        self.buffer_size_input.setEnabled(not running)
        self.parallel_envs_input.setEnabled(
            not running and self.training_mode_selector.currentData() != "ppo"
        )
        self.btn_choose_output.setEnabled(not running)
        is_staged = self.training_mode_selector.currentData() == "staged_sac"
        is_hit = self.training_mode_selector.currentData() == "hit_sac"
        has_baseline_picker = is_staged or is_hit
        self.btn_choose_baseline.setEnabled(not running and has_baseline_picker)
        self.btn_clear_baseline.setEnabled(
            not running and has_baseline_picker and self._baseline_model_path is not None
        )
        self.baseline_stage_selector.setEnabled(
            not running and is_staged and self._baseline_model_path is not None
        )
        self.training_mode_selector.setEnabled(not running)
        self.reward_mode_selector.setEnabled(
            not running
            and self.training_mode_selector.currentData()
            not in ("ppo", "puck_x_sac", "hit_sac", "staged_sac")
        )

    def _on_training_mode_changed(self, *_args) -> None:
        mode = self.training_mode_selector.currentData()
        is_ppo = mode == "ppo"
        is_puck_x = mode == "puck_x_sac"
        is_hit = mode == "hit_sac"
        is_staged = mode == "staged_sac"
        self.learning_rate_input.setEnabled(not is_ppo)
        self.buffer_size_input.setEnabled(not is_ppo)
        self.reward_mode_selector.setEnabled(
            not is_ppo and not is_puck_x and not is_hit and not is_staged
        )
        self.total_steps_input.setEnabled(not is_ppo)
        self.parallel_envs_input.setEnabled(self.btn_start.isEnabled() and not is_ppo)
        self.btn_choose_output.setEnabled(self.btn_start.isEnabled())
        has_baseline_picker = is_staged or is_hit
        self.baseline_title.setVisible(has_baseline_picker)
        self.baseline_path_label.setVisible(has_baseline_picker)
        self.btn_choose_baseline.setVisible(has_baseline_picker)
        self.btn_clear_baseline.setVisible(has_baseline_picker)
        self.baseline_stage_label.setVisible(is_staged)
        self.baseline_stage_selector.setVisible(is_staged)
        self.btn_choose_baseline.setEnabled(has_baseline_picker and self.btn_start.isEnabled())
        self.btn_clear_baseline.setEnabled(
            has_baseline_picker and self.btn_start.isEnabled() and self._baseline_model_path is not None
        )
        self.baseline_stage_selector.setEnabled(
            is_staged and self.btn_start.isEnabled() and self._baseline_model_path is not None
        )
        self.total_steps_label.setText(
            "Total Timesteps (fixed: 1,100,000)" if is_ppo else "Total Timesteps"
        )
        self.output_model_title.setText(
            "Final PPO Model"
            if is_ppo
            else "Puck X Alignment SAC Model"
            if is_puck_x
            else "Puck Hit SAC Model"
            if is_hit
            else "Staged SAC Checkpoint Prefix"
            if is_staged
            else "Output Model"
        )
        self.output_path_label.setText(
            self._ppo_output_path
            if is_ppo
            else self._puck_alignment_output_path
            if is_puck_x
            else self._hit_output_path
            if is_hit
            else self._staged_output_path
            if is_staged
            else self._sac_output_path
        )
        self.loss_label.setText("Value loss: --" if is_ppo else "Critic loss: --")
        if is_puck_x:
            self.mode_hint_label.setText(
                "Trains a 12D SAC policy to align the robot's physical X (table width) "
                "with the puck's X at up to 500 mm/s while holding physical Y (table length) near a fixed point."
            )
        elif is_hit:
            self.mode_hint_label.setText(
                "Trains the robot to strike the puck hard toward the opponent's goal. "
                "Optionally initializes from a compatible trained SAC baseline."
            )
        elif is_staged:
            self.mode_hint_label.setText(
                "Trains two SAC phases: puck alignment (20%) followed by alignment "
                "with a moving puck (80%). "
                "Optionally select a compatible trained SAC baseline and choose which "
                "stage to resume. Uses CUDA when available; staged models are capped "
                "at 500 mm/s per axis."
            )
        elif is_ppo:
            self.mode_hint_label.setText("Three-stage PPO hockey curriculum.")
        else:
            self.mode_hint_label.setText("Train the SAC air-hockey policy against the selected reward profile.")
        if not self.btn_start.isEnabled():
            return
        self.status_label.setText(
            "Ready for PPO curriculum"
            if is_ppo
            else "Ready for puck-X alignment SAC training"
            if is_puck_x
            else "Ready for puck-hit SAC training"
            if is_hit
            else "Ready for staged SAC skill training"
            if is_staged
            else "Ready for SAC training"
        )

    def _on_stage_changed(self, stage: str) -> None:
        self.stage_label.setText(f"Current stage: {stage}")

    def _update_progress(self, current_step: int, total_steps: int) -> None:
        percentage = current_step / max(total_steps, 1)
        self.progress_bar.setValue(int(np_clip_0_1(percentage) * 1000))
        self.progress_label.setText(f"{current_step:,} / {total_steps:,} steps")

    def _update_metrics(self, mean_reward: float, fps: float, loss: float) -> None:
        self.reward_label.setText(f"Mean reward: {mean_reward:.3f}")
        self.fps_label.setText(f"FPS: {fps:.1f}")
        self.loss_label.setText(f"Critic loss: {loss:.5f}")

    def _on_training_status(self, message: str) -> None:
        self.status_label.setText(message)
        prefix = "Training running on "
        if message.startswith(prefix):
            self.device_label.setText(f"Compute device: {message[len(prefix):]}")

    def _on_model_saved(self, file_path: str) -> None:
        self.status_label.setText(f"Model saved: {file_path}")

    def _on_training_error(self, message: str) -> None:
        self.status_label.setText(message)

    def _on_worker_finished(self) -> None:
        self._cpu_timer.stop()
        if psutil is not None:
            self._update_cpu_usage()
        self._set_training_controls(running=False)
        self.btn_pause.setText("PAUSE")

    def _start_cpu_monitor(self) -> None:
        if psutil is None:
            self.cpu_usage_label.setText("Training CPU: install psutil to show core usage")
            return
        try:
            self._cpu_root_process = psutil.Process(os.getpid())
            self._cpu_processes = {self._cpu_root_process.pid: self._cpu_root_process}
            self._cpu_root_process.cpu_percent(interval=None)  # Prime the one-second sampler.
            self.cpu_usage_label.setText(
                f"Training CPU: sampling | parallel environments: {self.parallel_envs_input.value()}"
            )
            self._cpu_timer.start()
        except psutil.Error:
            self.cpu_usage_label.setText("Training CPU: unavailable")

    def _update_cpu_usage(self) -> None:
        if psutil is None or self._cpu_root_process is None:
            return
        try:
            current_processes = [
                self._cpu_root_process,
                *self._cpu_root_process.children(recursive=True),
            ]
            for process in current_processes:
                self._cpu_processes.setdefault(process.pid, process)
            active = {}
            total_percent = 0.0
            for pid, process in self._cpu_processes.items():
                try:
                    if process.is_running():
                        active[pid] = process
                        total_percent += process.cpu_percent(interval=None)
                except psutil.Error:
                    continue
            self._cpu_processes = active
            displayed_percent = min(total_percent, 100.0 * self._logical_cpu_count)
            used_cores = displayed_percent / 100.0
            self.cpu_usage_label.setText(
                f"Training CPU: {used_cores:.1f} / {self._logical_cpu_count} logical cores "
                f"({displayed_percent:.0f}%) | "
                f"parallel environments: {self.parallel_envs_input.value()}"
            )
        except psutil.Error:
            self.cpu_usage_label.setText("Training CPU: unavailable")

    def closeEvent(self, event) -> None:
        worker = self.trainer_worker
        if worker is not None and worker.isRunning():
            worker.stop_training()
            worker.wait(3000)
        super().closeEvent(event)


def np_clip_0_1(value: float) -> float:
    """Clamp dashboard progress to the closed unit interval."""
    return max(0.0, min(1.0, float(value)))
