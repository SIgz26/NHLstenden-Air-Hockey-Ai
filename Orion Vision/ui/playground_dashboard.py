"""Interactive PyQt playground for human and policy air-hockey matches."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QElapsedTimer, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ai.air_hockey_env import AirHockeyGymEnv
from core.match_simulator import (
    AI_VS_AI,
    PLAYGROUND_CONTROLLERS,
    MatchSimulator,
    mouse_position_to_world,
)
from core.state_script_controller import StateScriptController
from ui.widgets.digital_twin_widget import DigitalTwinWidget

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "models"
CONTROLLER_LABELS = {
    "mouse": "Muis",
    "sac": "SAC-model",
    "simple_striker": "SimpleStrikerOpponent",
    "complex": "ComplexOpponent",
    "state_script": "StateScriptController",
}


class MatchFieldWidget(DigitalTwinWidget):
    """Digital-twin field that turns mouse movement into a left-mallet target."""

    target_changed = pyqtSignal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(refresh_hz=30.0, parent=parent)
        self.setMouseTracking(True)
        self._control_enabled = False
        self._right_control_enabled = False
        self._mouse_target: tuple[float, float] | None = None
        self._show_state_zones = True
        self.state_name = "STATE_WAIT"
        self.active_zones: tuple[str, ...] = ()
        self.dwell_time_s = 0.0
        self.setCursor(Qt.CrossCursor)

    def set_control_enabled(
        self, enabled: bool, right_enabled: bool = False
    ) -> None:
        self._control_enabled = bool(enabled)
        self._right_control_enabled = bool(right_enabled)
        self._mouse_target = None
        self.setCursor(
            Qt.CrossCursor if enabled or right_enabled else Qt.ArrowCursor
        )
        self.update()

    def set_zone_overlay_visible(self, visible: bool) -> None:
        self._show_state_zones = bool(visible)
        self.update()

    def set_state_monitor(self, monitor: StateScriptController) -> None:
        self.state_name = monitor.state_name
        self.active_zones = monitor.active_zones
        self.dwell_time_s = monitor.dwell_time_s
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._control_enabled or self._right_control_enabled:
            field = self._field_rect()
            target = mouse_position_to_world(
                event.pos().x(),
                event.pos().y(),
                field.left(),
                field.top(),
                field.width(),
                field.height(),
            )
            self._mouse_target = target
            self.target_changed.emit(*target)
            self.update()
        super().mouseMoveEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        field = self._field_rect()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        self._draw_state_badge(painter, field)
        if (
            (self._control_enabled or self._right_control_enabled)
            and self._mouse_target is not None
        ):
            target = self._mouse_target
            normalized_x = 2.0 * target[0] / AirHockeyGymEnv.FIELD_LENGTH_M
            normalized_y = 2.0 * target[1] / AirHockeyGymEnv.FIELD_WIDTH_M
            point = self._field_point(field, normalized_x, normalized_y)
            painter.setPen(QPen(QColor("#9be564"), 2.0, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            mallet_radius = self._robot_marker_radius(field)
            painter.drawEllipse(point, mallet_radius, mallet_radius)
        painter.end()

    def _paint_custom_field_overlay(self, painter: QPainter, field: QRectF) -> None:
        if self._show_state_zones:
            self._draw_state_zones(painter, field)

    def _draw_state_zones(self, painter: QPainter, field: QRectF) -> None:
        half_length = AirHockeyGymEnv.FIELD_LENGTH_M / 2.0
        half_width = AirHockeyGymEnv.FIELD_WIDTH_M / 2.0
        scale = 1000.0
        back_depth = StateScriptController.BACK_WALL_DEPTH_MM / scale
        attack_start = (
            -half_length
            + StateScriptController.ATTACK_FIELD_BACK_OFFSET_MM / scale
        )
        attack_end = (
            attack_start + StateScriptController.ATTACK_FIELD_LENGTH_MM / scale
        )
        x_minus_depth = StateScriptController.X_MINUS_WALL_DEPTH_MM / scale
        x_plus_depth = StateScriptController.X_PLUS_WALL_DEPTH_MM / scale

        def zone_rect(length_start: float, length_end: float, width_start: float, width_end: float):
            first = self._field_point(
                field, length_start / half_length, -width_start / half_width
            )
            second = self._field_point(
                field, length_end / half_length, -width_end / half_width
            )
            return QRectF(first, second).normalized()

        zones = (
            ("ACHTERWAND", zone_rect(-half_length, -half_length + back_depth, -half_width, half_width), QColor(245, 180, 75, 92), "#ffe0a6"),
            ("AANVALSVELD", zone_rect(attack_start, attack_end, -half_width, half_width), QColor(56, 189, 138, 48), "#82e0b3"),
            ("HOLD_LINE", zone_rect(attack_end, 0.0, -half_width, half_width), QColor(232, 198, 83, 34), "#f2db8a"),
            ("ZIJWAND X−", zone_rect(-half_length, 0.0, -half_width, -half_width + x_minus_depth), QColor(232, 106, 92, 82), "#ffd0c9"),
            ("ZIJWAND X+", zone_rect(-half_length, 0.0, half_width - x_plus_depth, half_width), QColor(162, 124, 224, 82), "#e5d7ff"),
            ("VERDEDIGINGSVELD", zone_rect(0.0, half_length, -half_width, half_width), QColor(77, 156, 217, 38), "#9ac9f0"),
        )
        painter.save()
        painter.setClipRect(field)
        painter.setFont(QFont(self.font().family(), 8, QFont.DemiBold))
        for label, rect, fill, text_color in zones:
            painter.fillRect(rect, fill)
            painter.setPen(QColor(text_color))
            label_rect = rect.adjusted(2.0, 2.0, -2.0, -2.0)
            if label == "ACHTERWAND":
                painter.save()
                painter.translate(rect.center())
                painter.rotate(-90.0)
                painter.drawText(
                    QRectF(-rect.height() / 2.0, -rect.width() / 2.0, rect.height(), rect.width()),
                    Qt.AlignCenter,
                    label,
                )
                painter.restore()
            else:
                painter.drawText(label_rect, Qt.AlignCenter, label)
        painter.restore()

    def _draw_state_badge(self, painter: QPainter, field: QRectF) -> None:
        badge = QRectF(
            field.center().x() - field.width() * 0.44,
            field.top() + 18.0,
            field.width() * 0.88,
            48.0,
        )
        zone_text = " / ".join(self.active_zones) if self.active_zones else "GEEN VELD"
        painter.save()
        painter.setPen(QPen(QColor("#b7e477"), 1.0))
        painter.setBrush(QColor(13, 22, 18, 225))
        painter.drawRoundedRect(badge, 8.0, 8.0)
        painter.setPen(QColor("#eaf5dd"))
        painter.setFont(QFont(self.font().family(), 10, QFont.Bold))
        painter.drawText(
            QRectF(badge.left() + 8.0, badge.top() + 4.0, badge.width() - 16.0, 20.0),
            Qt.AlignCenter,
            self.state_name,
        )
        painter.setFont(QFont(self.font().family(), 8, QFont.DemiBold))
        painter.setPen(QColor("#b7e477"))
        painter.drawText(
            QRectF(badge.left() + 8.0, badge.top() + 24.0, badge.width() - 16.0, 18.0),
            Qt.AlignCenter,
            f"{zone_text}  |  {self.dwell_time_s:.2f} s",
        )
        painter.restore()

class PlaygroundDashboard(QWidget):
    """Configure and run a local 100 Hz match simulation."""

    SIM_DT = AirHockeyGymEnv.DT

    def __init__(self, on_back_callback=None) -> None:
        super().__init__()
        self.on_back = on_back_callback
        self.simulator: MatchSimulator | None = None
        self.left_score = 0
        self.right_score = 0
        self._accumulator = 0.0
        self._clock = QElapsedTimer()
        self._build_ui()

        self._simulation_timer = QTimer(self)
        self._simulation_timer.setTimerType(Qt.PreciseTimer)
        self._simulation_timer.setInterval(4)
        self._simulation_timer.timeout.connect(self._advance_simulation)

        self._hud_timer = QTimer(self)
        self._hud_timer.setInterval(33)
        self._hud_timer.timeout.connect(self._refresh_hud)

    def _build_ui(self) -> None:
        self.setStyleSheet(
            "QWidget { background: #111715; color: #e6e9dd; }"
            "QFrame#PlayPanel { background: #18211e; border: 1px solid #34463e; border-radius: 6px; }"
            "QPushButton { background: #202b26; color: #eef4e9; border: 1px solid #547366; padding: 8px 12px; border-radius: 4px; }"
            "QPushButton:hover { background: #2a3b33; }"
            "QComboBox { background: #111715; color: #eef4e9; border: 1px solid #547366; padding: 6px; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 24)
        root.setSpacing(12)

        header = QHBoxLayout()
        if self.on_back is not None:
            self.btn_back = QPushButton("BACK TO MENU")
            self.btn_back.clicked.connect(self._back_to_menu)
            header.addWidget(self.btn_back)
        title = QLabel("PLAYGROUND // MATCH SIMULATOR")
        title.setStyleSheet("color: #b7e477; font-size: 18px; font-weight: bold;")
        header.addWidget(title)
        header.addStretch()
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)
        root.addLayout(body, stretch=1)

        setup_panel = QFrame()
        setup_panel.setObjectName("PlayPanel")
        setup = QVBoxLayout(setup_panel)
        setup.setContentsMargins(14, 14, 14, 14)
        setup.setSpacing(9)
        setup.addWidget(self._section_title("MATCH SETUP"))

        self.left_controller_selector = QComboBox()
        self.right_controller_selector = QComboBox()
        for selector in (self.left_controller_selector, self.right_controller_selector):
            for controller in PLAYGROUND_CONTROLLERS:
                selector.addItem(CONTROLLER_LABELS[controller], controller)
            selector.currentIndexChanged.connect(self._on_controller_changed)
        self.right_controller_selector.setCurrentIndex(
            self.right_controller_selector.findData("complex")
        )
        setup.addWidget(QLabel("Links (eigen kant)"))
        setup.addWidget(self.left_controller_selector)
        setup.addWidget(QLabel("Rechts (tegenstander)"))
        setup.addWidget(self.right_controller_selector)

        self.model_a_selector = QComboBox()
        self.model_b_selector = QComboBox()
        self._refresh_model_lists()
        setup.addWidget(QLabel("SAC-model links"))
        setup.addWidget(self.model_a_selector)
        self.btn_model_a = QPushButton("LOAD MODEL A (.ZIP)")
        self.btn_model_a.clicked.connect(lambda: self._choose_model(self.model_a_selector))
        setup.addWidget(self.btn_model_a)

        setup.addWidget(QLabel("SAC-model rechts"))
        setup.addWidget(self.model_b_selector)
        self.btn_model_b = QPushButton("LOAD MODEL B (.ZIP)")
        self.btn_model_b.clicked.connect(lambda: self._choose_model(self.model_b_selector))
        setup.addWidget(self.btn_model_b)

        self.mode_hint = QLabel()
        self.mode_hint.setWordWrap(True)
        self.mode_hint.setStyleSheet("color: #a9b8ad;")
        self.mode_hint.setText(
            "Kies voor elke tafelhelft onafhankelijk een bestaande controller. "
            "Rechts worden lengte-observaties en acties gespiegeld."
        )
        setup.addWidget(self.mode_hint)

        self.btn_start = QPushButton("START MATCH")
        self.btn_start.clicked.connect(self.start_match)
        self.btn_pause = QPushButton("PAUSE")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_reset_puck = QPushButton("RESET PUCK")
        self.btn_reset_puck.setEnabled(False)
        self.btn_reset_puck.clicked.connect(self.reset_puck)
        setup.addWidget(self.btn_start)
        setup.addWidget(self.btn_pause)
        setup.addWidget(self.btn_reset_puck)
        setup.addStretch()
        body.addWidget(setup_panel, stretch=0)

        arena_panel = QFrame()
        arena_panel.setObjectName("PlayPanel")
        arena_layout = QVBoxLayout(arena_panel)
        arena_layout.setContentsMargins(14, 14, 14, 14)
        arena_layout.setSpacing(10)

        hud = QHBoxLayout()
        self.left_score_label = QLabel("LEFT  0")
        self.left_score_label.setStyleSheet("color: #71d6e5; font-size: 20px; font-weight: bold;")
        self.match_time_label = QLabel("00:00.00")
        self.match_time_label.setStyleSheet("color: #e6e9dd; font-size: 17px; font-weight: bold;")
        self.right_score_label = QLabel("0  RIGHT")
        self.right_score_label.setStyleSheet("color: #ed796e; font-size: 20px; font-weight: bold;")
        self.puck_speed_label = QLabel("PUCK  0.00 m/s")
        hud.addWidget(self.left_score_label)
        hud.addStretch()
        hud.addWidget(self.match_time_label)
        hud.addStretch()
        hud.addWidget(self.right_score_label)
        hud.addSpacing(18)
        hud.addWidget(self.puck_speed_label)
        arena_layout.addLayout(hud)

        self.field_overlays_toggle = QCheckBox("Toon alle veldvakken")
        self.field_overlays_toggle.setChecked(True)
        arena_layout.addWidget(self.field_overlays_toggle, alignment=Qt.AlignHCenter)

        self.field = MatchFieldWidget()
        self.field.setMinimumSize(480, 340)
        self.field.target_changed.connect(self._set_human_target)
        self.field_overlays_toggle.toggled.connect(
            self.field.set_zone_overlay_visible
        )
        arena_layout.addWidget(self.field, stretch=1)
        self.status_label = QLabel("Kies twee controllers en druk op START MATCH.")
        self.status_label.setWordWrap(True)
        arena_layout.addWidget(self.status_label)
        body.addWidget(arena_panel, stretch=1)
        self._on_controller_changed()

    @staticmethod
    def _section_title(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("color: #b7e477; font-weight: bold;")
        return label

    def _refresh_model_lists(self) -> None:
        models = sorted(MODEL_ROOT.rglob("*.zip")) if MODEL_ROOT.exists() else []
        for selector in (self.model_a_selector, self.model_b_selector):
            selector.clear()
            for model_path in models:
                try:
                    label = str(model_path.relative_to(PROJECT_ROOT))
                except ValueError:
                    label = str(model_path)
                selector.addItem(label, str(model_path))

    def _choose_model(self, selector: QComboBox) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Stable-Baselines3 model",
            str(MODEL_ROOT),
            "Model archive (*.zip)",
        )
        if not path:
            return
        file_path = Path(path)
        existing = selector.findData(str(file_path))
        if existing < 0:
            selector.addItem(file_path.name, str(file_path))
            existing = selector.count() - 1
        selector.setCurrentIndex(existing)

    def _on_controller_changed(self, *_args) -> None:
        if not hasattr(self, "model_a_selector"):
            return
        setup_enabled = self.simulator is None
        left_is_sac = self.left_controller_selector.currentData() == "sac"
        right_is_sac = self.right_controller_selector.currentData() == "sac"
        self.model_a_selector.setEnabled(setup_enabled and left_is_sac)
        self.btn_model_a.setEnabled(setup_enabled and left_is_sac)
        self.model_b_selector.setEnabled(setup_enabled and right_is_sac)
        self.btn_model_b.setEnabled(setup_enabled and right_is_sac)
        self.left_controller_selector.setEnabled(setup_enabled)
        self.right_controller_selector.setEnabled(setup_enabled)
        self.field.set_control_enabled(
            self.left_controller_selector.currentData() == "mouse",
            self.right_controller_selector.currentData() == "mouse",
        )

    def _selected_model_path(self, selector: QComboBox) -> str | None:
        data = selector.currentData()
        return str(data) if data else None

    def start_match(self) -> None:
        self._simulation_timer.stop()
        self._hud_timer.stop()
        if self.simulator is not None:
            self.simulator.close()
            self.simulator = None
        try:
            self.simulator = MatchSimulator(
                mode=AI_VS_AI,
                model_a_path=self._selected_model_path(self.model_a_selector),
                model_b_path=self._selected_model_path(self.model_b_selector),
                seed=int(time.time_ns() % (2**32)),
                left_controller=self.left_controller_selector.currentData(),
                right_controller=self.right_controller_selector.currentData(),
            )
        except (ValueError, OSError) as exc:
            self.btn_pause.setEnabled(False)
            self.btn_reset_puck.setEnabled(False)
            self._set_setup_enabled(True)
            QMessageBox.warning(self, "Could not start match", str(exc))
            return

        self.left_score = 0
        self.right_score = 0
        self._accumulator = 0.0
        self.field.update_observation_vector(self.simulator.observation)
        self._on_controller_changed()
        self._set_setup_enabled(False)
        self.btn_pause.setText("PAUSE")
        self.btn_pause.setEnabled(True)
        self.btn_reset_puck.setEnabled(True)
        self.status_label.setText(
            "Match running: "
            f"{CONTROLLER_LABELS[self.left_controller_selector.currentData()]} vs "
            f"{CONTROLLER_LABELS[self.right_controller_selector.currentData()]}"
        )
        self._clock.start()
        self._simulation_timer.start()
        self._hud_timer.start()
        self._refresh_hud()

    def toggle_pause(self) -> None:
        if self.simulator is None:
            return
        if self._simulation_timer.isActive():
            self._simulation_timer.stop()
            self._hud_timer.stop()
            self.btn_pause.setText("RESUME")
            self.status_label.setText("Match paused")
        else:
            self._clock.start()
            self._simulation_timer.start()
            self._hud_timer.start()
            self.btn_pause.setText("PAUSE")
            self.status_label.setText("Match running")

    def reset_puck(self) -> None:
        if self.simulator is None:
            return
        self.simulator.reset_puck()
        self.field.update_observation_vector(self.simulator.observation)
        self._refresh_hud()
        self.status_label.setText("Puck reset to center; score and match time retained.")

    def _back_to_menu(self) -> None:
        self._simulation_timer.stop()
        self._hud_timer.stop()
        if self.simulator is not None:
            self.simulator.close()
            self.simulator = None
        self.btn_pause.setEnabled(False)
        self.btn_reset_puck.setEnabled(False)
        self.btn_pause.setText("PAUSE")
        self._set_setup_enabled(True)
        self._on_controller_changed()
        if self.on_back is not None:
            self.on_back()

    def _set_setup_enabled(self, enabled: bool) -> None:
        self.left_controller_selector.setEnabled(enabled)
        self.right_controller_selector.setEnabled(enabled)
        self.model_a_selector.setEnabled(
            enabled and self.left_controller_selector.currentData() == "sac"
        )
        self.model_b_selector.setEnabled(
            enabled and self.right_controller_selector.currentData() == "sac"
        )
        self.btn_model_a.setEnabled(
            enabled and self.left_controller_selector.currentData() == "sac"
        )
        self.btn_model_b.setEnabled(
            enabled and self.right_controller_selector.currentData() == "sac"
        )

    def _set_human_target(self, x_m: float, y_m: float) -> None:
        if self.simulator is not None:
            if self.left_controller_selector.currentData() == "mouse":
                self.simulator.set_mouse_target(x_m, y_m)
            if self.right_controller_selector.currentData() == "mouse":
                self.simulator.set_right_mouse_target(x_m, y_m)

    def _advance_simulation(self) -> None:
        if self.simulator is None:
            return
        elapsed = min(self._clock.restart() / 1000.0, 0.1)
        self._accumulator += elapsed
        while self._accumulator >= self.SIM_DT:
            _, _, terminated, truncated, info = self.simulator.step()
            self._accumulator -= self.SIM_DT
            if terminated or truncated:
                scored_for = info.get("scored_for")
                if scored_for == "robot":
                    self.left_score += 1
                elif scored_for == "opponent":
                    self.right_score += 1
                if terminated:
                    self.simulator.reset_after_goal(scored_for)
                else:
                    self.simulator.observation, _ = self.simulator.env.reset()
                self.status_label.setText(
                    f"Goal: {'Left' if scored_for == 'robot' else 'Right'} player"
                    if terminated
                    else "Round time limit reached"
                )
        self._refresh_hud()

    def _refresh_hud(self) -> None:
        if self.simulator is None:
            return
        self.field.update_observation_vector(self.simulator.observation)
        self.left_score_label.setText(f"LEFT  {self.left_score}")
        self.right_score_label.setText(f"{self.right_score}  RIGHT")
        elapsed = self.simulator.elapsed_seconds
        minutes = int(elapsed // 60)
        seconds = elapsed % 60.0
        self.match_time_label.setText(f"{minutes:02d}:{seconds:05.2f}")
        self.puck_speed_label.setText(f"PUCK  {self.simulator.puck_speed_mps:.2f} m/s")
        monitor = getattr(self.simulator, "state_monitor", None)
        if monitor is not None:
            self.field.set_state_monitor(monitor)

    def closeEvent(self, event) -> None:
        self._simulation_timer.stop()
        self._hud_timer.stop()
        if self.simulator is not None:
            self.simulator.close()
        super().closeEvent(event)
