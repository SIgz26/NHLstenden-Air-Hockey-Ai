"""Interactive PyQt5 simulation window to visually inspect and approve reward functions."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ai.air_hockey_env import AirHockeyGymEnv
from ai.puck_x_alignment_env import PuckXAlignmentEnv
from ai.sac_skill_envs import ApproachPuckEnv, DirectedHitEnv, GentleContactEnv
from ai.square_route_env import SquareRouteEnv
from core.coordinate_contract import xy_action_to_velocity_mps
from ui.widgets.digital_twin_widget import DigitalTwinWidget


@dataclass
class ScenarioStepResult:
    observation: np.ndarray
    action_xy: np.ndarray
    reward: float
    episode_return: float
    reward_components: dict[str, float]
    done: bool
    status_note: str = ""


class RewardScenario:
    """Self-contained scripted scenario running against a live reward environment."""

    def __init__(
        self,
        group_id: str,
        group_title: str,
        file_label: str,
        scenario_title: str,
        description: str,
        max_steps: int,
        factory: Callable[[], object],
        policy_fn: Callable[[object, int, dict], np.ndarray],
        setup_fn: Callable[[object], None] | None = None,
    ) -> None:
        self.group_id = group_id
        self.group_title = group_title
        self.file_label = file_label
        self.scenario_title = scenario_title
        self.description = description
        self.max_steps = max_steps
        self._factory = factory
        self._policy_fn = policy_fn
        self._setup_fn = setup_fn
        self.env = None
        self.step_index = 0
        self.state: dict = {}
        self.done = False

    def reset(self) -> ScenarioStepResult:
        if self.env is not None:
            self.env.close()
        self.env = self._factory()
        self.env.reset(seed=42)
        if self._setup_fn is not None:
            self._setup_fn(self.env)
        self.step_index = 0
        self.state = {}
        self.done = False
        return ScenarioStepResult(
            observation=self.env.observation,
            action_xy=np.zeros(2, dtype=np.float32),
            reward=0.0,
            episode_return=0.0,
            reward_components={},
            done=False,
            status_note="Klaar om te starten",
        )

    def advance(self) -> ScenarioStepResult:
        if self.env is None:
            return self.reset()
        if self.done or self.step_index >= self.max_steps:
            self.done = True
            return ScenarioStepResult(
                observation=self.env.observation,
                action_xy=np.zeros(2, dtype=np.float32),
                reward=0.0,
                episode_return=float(self.env._episode_return),
                reward_components=self.state.get("last_components", {}),
                done=True,
                status_note="Scenario afgerond",
            )

        action = self._policy_fn(self.env, self.step_index, self.state)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_index += 1
        components = {
            k: float(v) for k, v in info.get("reward_components", {}).items()
        }
        self.state["last_components"] = components
        self.done = bool(terminated or truncated or self.step_index >= self.max_steps)

        note = "Actief"
        if terminated:
            if info.get("scored_for") == "robot":
                note = "Doelpunt voor robot!"
            elif info.get("scored_for") == "opponent":
                note = "Tegendoelpunt"
            elif info.get("safe_stop"):
                note = "Veilige stop bereikt"
            elif info.get("puck_contact") and isinstance(self.env, ApproachPuckEnv):
                note = "Puck geraakt (straf)"
            elif info.get("robot_contact"):
                note = f"Contact (rel. snelheid {info.get('relative_contact_speed_mps', 0.0):.2f} m/s)"
        elif truncated or self.step_index >= self.max_steps:
            note = "Max stappen bereikt"

        return ScenarioStepResult(
            observation=obs,
            action_xy=np.asarray(action, dtype=np.float32),
            reward=float(reward),
            episode_return=float(info.get("episode_return", self.env._episode_return)),
            reward_components=components,
            done=self.done,
            status_note=note,
        )

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None


def build_reward_scenarios() -> list[RewardScenario]:
    """Create live visual scenarios covering every reward function and guard."""
    scenarios: list[RewardScenario] = []

    # 1. AirHockeyGymEnv scenarios
    def setup_airhockey_hit(env: AirHockeyGymEnv) -> None:
        env._robot_position[:] = (-0.50, 0.0)
        env._robot_velocity[:] = (1.5, 0.0)
        env._puck_position[:] = (-0.35, 0.0)
        env._puck_velocity[:] = (0.0, 0.0)

    def policy_airhockey_hit(env: AirHockeyGymEnv, _step: int, state: dict) -> np.ndarray:
        if state.get("hit_done"):
            return np.asarray([0.0, 0.0], dtype=np.float32)
        if state.get("last_components", {}).get("robot_contact") is not None:
            state["hit_done"] = True
            return np.asarray([0.0, 0.0], dtype=np.float32)
        return np.asarray([0.0, 1.0], dtype=np.float32)

    scenarios.append(
        RewardScenario(
            group_id="airhockey",
            group_title="1. AirHockeyGymEnv",
            file_label="ai/air_hockey_env.py",
            scenario_title="Voorwaartse slag + clear (aggressive)",
            description="Robot raakt puck met voorwaartse impuls (+robot_contact + forward_impulse) en speelt hem over de middellijn (+clear_bonus).",
            max_steps=45,
            factory=lambda: AirHockeyGymEnv(seed=12, max_episode_steps=100, opponent_type="none", reward_mode="aggressive"),
            setup_fn=setup_airhockey_hit,
            policy_fn=policy_airhockey_hit,
        )
    )

    def setup_airhockey_backward(env: AirHockeyGymEnv) -> None:
        env._robot_position[:] = (-0.38, 0.0)
        env._robot_velocity[:] = (-1.1, 0.0)
        env._puck_position[:] = (-0.48, 0.0)
        env._puck_velocity[:] = (0.0, 0.0)

    scenarios.append(
        RewardScenario(
            group_id="airhockey",
            group_title="1. AirHockeyGymEnv",
            file_label="ai/air_hockey_env.py",
            scenario_title="Anti-exploit: tik richting eigen doel",
            description="Achterwaarts raken richting eigen doel geeft GEEN contact-bonus maar own_goal_hit_penalty.",
            max_steps=40,
            factory=lambda: AirHockeyGymEnv(seed=2, max_episode_steps=100, opponent_type="none", reward_mode="balanced"),
            setup_fn=setup_airhockey_backward,
            policy_fn=lambda _e, _s, _st: np.asarray([0.0, -1.0], dtype=np.float32),
        )
    )

    def setup_airhockey_wall(env: AirHockeyGymEnv) -> None:
        env._robot_position[:] = (-0.18, 0.0)
        env._robot_velocity[:] = (0.4, 0.0)
        env._puck_position[:] = (-0.45, 0.20)
        env._puck_velocity[:] = (0.0, 0.0)

    scenarios.append(
        RewardScenario(
            group_id="airhockey",
            group_title="1. AirHockeyGymEnv",
            file_label="ai/air_hockey_env.py",
            scenario_title="Anti-exploit: duwen tegen voorgrens",
            description="Continu tegen de NUC-voorgrens drukken geeft wall_proximity én wall_push straf (gemeten vóór de edge guard).",
            max_steps=40,
            factory=lambda: AirHockeyGymEnv(seed=13, max_episode_steps=100, opponent_type="none", reward_mode="defensive"),
            setup_fn=setup_airhockey_wall,
            policy_fn=lambda _e, _s, _st: np.asarray([0.0, 1.0], dtype=np.float32),
        )
    )

    # 2. ApproachPuckEnv scenarios
    def setup_approach(env: ApproachPuckEnv) -> None:
        env._puck_position[:] = (-0.35, 0.0)
        env._approach_target[:] = (-0.35 - env.APPROACH_GAP_M, 0.0)
        env._robot_position[:] = (-0.76, 0.14)
        env._robot_velocity[:] = (0.0, 0.0)
        env._previous_approach_distance = float(
            np.linalg.norm(env._robot_position - env._approach_target)
        )

    def policy_approach_safe(env: ApproachPuckEnv, _s: int, _st: dict) -> np.ndarray:
        diff = env._approach_target - env._robot_position
        return np.asarray(
            [np.clip(diff[1] * 8.0, -1.0, 1.0), np.clip(diff[0] * 8.0, -1.0, 1.0)],
            dtype=np.float32,
        )

    def policy_approach_crash(env: ApproachPuckEnv, _s: int, _st: dict) -> np.ndarray:
        diff_y = env._puck_position[1] - env._robot_position[1]
        return np.asarray([np.clip(diff_y * 6.0, -1.0, 1.0), 1.0], dtype=np.float32)

    scenarios.append(
        RewardScenario(
            group_id="approach",
            group_title="2. ApproachPuckEnv",
            file_label="ai/sac_skill_envs.py",
            scenario_title="Veilig stoppen op 14 cm voor de puck",
            description="Robot stuurt naar het stopdoel (-0.49m) zonder puck-contact en krijgt +2.0 safe_stop_bonus.",
            max_steps=130,
            factory=lambda: ApproachPuckEnv(seed=4),
            setup_fn=setup_approach,
            policy_fn=policy_approach_safe,
        )
    )
    scenarios.append(
        RewardScenario(
            group_id="approach",
            group_title="2. ApproachPuckEnv",
            file_label="ai/sac_skill_envs.py",
            scenario_title="Puck raken -> straf & afbreken",
            description="Doorrijden tegen de puck veroorzaakt puck_collision_penalty (-2.0) en beëindigt de episode direct.",
            max_steps=130,
            factory=lambda: ApproachPuckEnv(seed=4),
            setup_fn=setup_approach,
            policy_fn=policy_approach_crash,
        )
    )

    # 3. GentleContactEnv scenarios
    def setup_gentle(env: GentleContactEnv) -> None:
        env._puck_position[:] = (-0.35, 0.0)
        env._puck_velocity[:] = (0.0, 0.0)
        env._robot_position[:] = (-0.54, 0.0)
        env._robot_velocity[:] = (0.0, 0.0)

    scenarios.append(
        RewardScenario(
            group_id="gentle",
            group_title="3. GentleContactEnv",
            file_label="ai/sac_skill_envs.py",
            scenario_title="Zacht contact (0.075 m/s) — hoge return",
            description="Rustig aantikken levert ~+2.89 return op (gentle_contact +3.08).",
            max_steps=180,
            factory=lambda: GentleContactEnv(seed=5),
            setup_fn=setup_gentle,
            policy_fn=lambda _e, _s, _st: np.asarray([0.0, 0.15], dtype=np.float32),
        )
    )
    scenarios.append(
        RewardScenario(
            group_id="gentle",
            group_title="3. GentleContactEnv",
            file_label="ai/sac_skill_envs.py",
            scenario_title="Voluit botsen (0.50 m/s) — lagere return",
            description="Hard botsen levert nog maar ~+1.35 return op door de veel lagere gentle_contact-bonus.",
            max_steps=80,
            factory=lambda: GentleContactEnv(seed=5),
            setup_fn=setup_gentle,
            policy_fn=lambda _e, _s, _st: np.asarray([0.0, 1.0], dtype=np.float32),
        )
    )

    # 4. DirectedHitEnv scenarios
    def setup_directed(env: DirectedHitEnv) -> None:
        env._puck_position[:] = (-0.32, 0.0)
        env._puck_velocity[:] = (0.0, 0.0)
        env._robot_position[:] = (-0.52, 0.08)
        env._robot_velocity[:] = (0.0, 0.0)

    def policy_directed_aligned(env: DirectedHitEnv, _s: int, _st: dict) -> np.ndarray:
        if abs(env._robot_position[1] - env._puck_position[1]) > 0.015 and env._robot_position[0] < env._puck_position[0] - 0.12:
            ax = np.clip((env._puck_position[1] - env._robot_position[1]) * 10.0, -1.0, 1.0)
            return np.asarray([ax, 0.0], dtype=np.float32)
        ax = np.clip((env._puck_position[1] - env._robot_position[1]) * 8.0, -1.0, 1.0)
        return np.asarray([ax, 1.0], dtype=np.float32)

    def policy_directed_angled(env: DirectedHitEnv, _s: int, _st: dict) -> np.ndarray:
        ax = np.clip((env._puck_position[1] - env._robot_position[1]) * 5.0, -1.0, 1.0)
        return np.asarray([ax, 1.0], dtype=np.float32)

    scenarios.append(
        RewardScenario(
            group_id="directed",
            group_title="4. DirectedHitEnv",
            file_label="ai/sac_skill_envs.py",
            scenario_title="Eerst uitlijnen, dan recht op doel slaan",
            description="Zijwaarts uitlijnen achter de puck en daarna vol op doel slaan levert hoogste aimed_hit-return op.",
            max_steps=90,
            factory=lambda: DirectedHitEnv(seed=6),
            setup_fn=setup_directed,
            policy_fn=policy_directed_aligned,
        )
    )
    scenarios.append(
        RewardScenario(
            group_id="directed",
            group_title="4. DirectedHitEnv",
            file_label="ai/sac_skill_envs.py",
            scenario_title="Direct schuin raken (haastig)",
            description="Zonder uitlijnen direct schuin raken levert minder aimed_hit richting doel op.",
            max_steps=60,
            factory=lambda: DirectedHitEnv(seed=6),
            setup_fn=setup_directed,
            policy_fn=policy_directed_angled,
        )
    )

    # 5. PuckXAlignmentEnv scenario
    def setup_alignment(env: PuckXAlignmentEnv) -> None:
        env._puck_position[:] = (0.10, 0.25)
        env._puck_velocity[:] = (0.0, 0.0)
        env._robot_position[:] = (-0.55, -0.25)
        env._robot_velocity[:] = (0.0, 0.0)
        env._previous_alignment_error = env._alignment_error()

    def policy_alignment(env: PuckXAlignmentEnv, _s: int, _st: dict) -> np.ndarray:
        err = env._puck_position[1] - env._robot_position[1]
        return np.asarray([np.clip(err * 5.0, -1.0, 1.0), 0.0], dtype=np.float32)

    scenarios.append(
        RewardScenario(
            group_id="alignment",
            group_title="5. PuckXAlignmentEnv",
            file_label="ai/puck_x_alignment_env.py",
            scenario_title="Zijwaartse X-uitlijning met vaste Y",
            description="Mallet lijnt zich in X uit met de puck zonder constante Y-ruis in de reward.",
            max_steps=140,
            factory=lambda: PuckXAlignmentEnv(seed=7),
            setup_fn=setup_alignment,
            policy_fn=policy_alignment,
        )
    )

    # 6. SquareRouteEnv scenario
    def setup_square(env: SquareRouteEnv) -> None:
        env._robot_position[:] = env._route[0]
        env._robot_velocity[:] = (0.0, 0.0)
        env._previous_route_error = env._route_projection(env._robot_position)[0]

    def policy_square(env: SquareRouteEnv, _s: int, _st: dict) -> np.ndarray:
        _err, pt, tan = env._route_projection(env._robot_position)
        desired = tan * env.TARGET_ROUTE_SPEED_MPS + (pt - env._robot_position) * 4.0
        return np.asarray(
            [np.clip(desired[1] / 1.5, -1.0, 1.0), np.clip(desired[0] / 1.8, -1.0, 1.0)],
            dtype=np.float32,
        )

    scenarios.append(
        RewardScenario(
            group_id="square",
            group_title="6. SquareRouteEnv",
            file_label="ai/square_route_env.py",
            scenario_title="Afgerond vierkant met de klok mee (0.35 m/s)",
            description="Robot volgt het afgeronde vierkant met de klok mee en scoort doorlopend clockwise_progress.",
            max_steps=320,
            factory=lambda: SquareRouteEnv(seed=7),
            setup_fn=setup_square,
            policy_fn=policy_square,
        )
    )

    return scenarios


class RewardSimulationReviewWindow(QWidget):
    """Live 2D simulation window using DigitalTwinWidget for reward inspection."""

    def __init__(self, test_summary: str = "") -> None:
        super().__init__()
        self.scenarios = build_reward_scenarios()
        self.approvals: dict[str, str] = {}
        self.current_index = 0
        self.paused = False
        self.steps_per_tick = 1
        self._test_summary = test_summary
        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._on_tick)
        self._load_scenario(0)
        self._timer.start()

    def _build_ui(self) -> None:
        self.setWindowTitle("Orion Vision | Test Reward Functions — Live Simulatie & Goedkeuring")
        self.resize(1120, 680)
        self.setStyleSheet(
            "QWidget { background: #111715; color: #e6e9dd; font-size: 13px; }"
            "QFrame#Panel { background: #18211e; border: 1px solid #34463e; border-radius: 8px; }"
            "QPushButton { background: #202b26; color: #eef4e9; border: 1px solid #547366; padding: 7px 12px; border-radius: 5px; }"
            "QPushButton:hover { background: #2a3b33; }"
            "QComboBox { background: #111715; color: #eef4e9; border: 1px solid #547366; padding: 6px; border-radius: 4px; }"
            "QProgressBar { background: #111715; border: 1px solid #34463e; border-radius: 4px; text-align: center; height: 16px; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header
        header = QHBoxLayout()
        title = QLabel("REWARD FUNCTIES // LIVE TEST SIMULATIE")
        title.setStyleSheet("color: #b7e477; font-size: 16px; font-weight: bold;")
        header.addWidget(title)
        header.addStretch()
        if self._test_summary:
            test_lbl = QLabel(self._test_summary)
            test_lbl.setStyleSheet("color: #9be564; font-weight: bold;")
            header.addWidget(test_lbl)
        self.approval_counter_label = QLabel("Goedgekeurd: 0 / 6")
        self.approval_counter_label.setStyleSheet("color: #e6e9dd; font-weight: bold; padding-left: 12px;")
        header.addWidget(self.approval_counter_label)
        root.addLayout(header)

        # Scenario selector & controls
        controls = QFrame()
        controls.setObjectName("Panel")
        ctrl_layout = QHBoxLayout(controls)
        ctrl_layout.setContentsMargins(12, 8, 12, 8)
        ctrl_layout.addWidget(QLabel("Scenario:"))
        self.scenario_selector = QComboBox()
        for idx, sc in enumerate(self.scenarios):
            self.scenario_selector.addItem(f"{sc.group_title} — {sc.scenario_title}", idx)
        self.scenario_selector.currentIndexChanged.connect(self._on_selector_changed)
        ctrl_layout.addWidget(self.scenario_selector, stretch=1)

        self.btn_prev = QPushButton("◀ Vorige")
        self.btn_prev.clicked.connect(lambda: self._step_scenario(-1))
        ctrl_layout.addWidget(self.btn_prev)

        self.btn_play_pause = QPushButton("Pauze")
        self.btn_play_pause.clicked.connect(self._toggle_pause)
        ctrl_layout.addWidget(self.btn_play_pause)

        self.btn_replay = QPushButton("↺ Herstart")
        self.btn_replay.clicked.connect(lambda: self._load_scenario(self.current_index))
        ctrl_layout.addWidget(self.btn_replay)

        self.btn_next = QPushButton("Volgende ▶")
        self.btn_next.clicked.connect(lambda: self._step_scenario(1))
        ctrl_layout.addWidget(self.btn_next)

        self.speed_selector = QComboBox()
        self.speed_selector.addItem("0.5x", (40, 1))
        self.speed_selector.addItem("1x", (20, 1))
        self.speed_selector.addItem("2x", (10, 1))
        self.speed_selector.addItem("4x", (10, 2))
        self.speed_selector.setCurrentIndex(1)
        self.speed_selector.currentIndexChanged.connect(self._on_speed_changed)
        ctrl_layout.addWidget(self.speed_selector)
        root.addWidget(controls)

        # Main split: DigitalTwinWidget (left) + live reward breakdown (right)
        body = QHBoxLayout()
        body.setSpacing(12)
        root.addLayout(body, stretch=1)

        twin_panel = QFrame()
        twin_panel.setObjectName("Panel")
        twin_layout = QVBoxLayout(twin_panel)
        twin_layout.setContentsMargins(12, 12, 12, 12)
        self.description_label = QLabel("")
        self.description_label.setWordWrap(True)
        self.description_label.setStyleSheet("color: #c5d1c8;")
        twin_layout.addWidget(self.description_label)

        self.twin = DigitalTwinWidget(refresh_hz=60.0)
        twin_layout.addWidget(self.twin, stretch=1)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #9be564; font-family: Consolas, monospace;")
        twin_layout.addWidget(self.status_label)
        body.addWidget(twin_panel, stretch=3)

        # Right panel: metrics, reward components, approval
        side_panel = QFrame()
        side_panel.setObjectName("Panel")
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(12, 12, 12, 12)
        side_layout.setSpacing(8)

        self.file_label = QLabel("")
        self.file_label.setStyleSheet("color: #88a096; font-family: Consolas, monospace; font-size: 12px;")
        side_layout.addWidget(self.file_label)

        self.return_label = QLabel("Step reward: 0.000 | Episode return: 0.000")
        self.return_label.setStyleSheet("font-size: 14px; font-weight: bold; font-family: Consolas, monospace;")
        side_layout.addWidget(self.return_label)

        comp_title = QLabel("Reward-componenten (live per stap):")
        comp_title.setStyleSheet("color: #b7e477; font-weight: bold; padding-top: 4px;")
        side_layout.addWidget(comp_title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self.components_container = QWidget()
        self.components_layout = QVBoxLayout(self.components_container)
        self.components_layout.setContentsMargins(0, 0, 0, 0)
        self.components_layout.setSpacing(6)
        self.components_layout.addStretch()
        scroll.setWidget(self.components_container)
        side_layout.addWidget(scroll, stretch=1)

        # Approval row for current reward group
        approve_box = QHBoxLayout()
        self.btn_approve = QPushButton("✓ Goedkeuren")
        self.btn_approve.setStyleSheet("background: #224d33; border-color: #4ea86d; font-weight: bold;")
        self.btn_approve.clicked.connect(lambda: self._set_approval("approved"))
        approve_box.addWidget(self.btn_approve)

        self.btn_changes = QPushButton("✎ Aanpassen")
        self.btn_changes.setStyleSheet("background: #4d3b1e; border-color: #c28e3a; font-weight: bold;")
        self.btn_changes.clicked.connect(lambda: self._set_approval("changes"))
        approve_box.addWidget(self.btn_changes)
        side_layout.addLayout(approve_box)

        self.group_status_label = QLabel("Status: Nog te beoordelen")
        self.group_status_label.setAlignment(Qt.AlignCenter)
        side_layout.addWidget(self.group_status_label)

        body.addWidget(side_panel, stretch=2)

        # Footer group summary chips
        self.footer_layout = QHBoxLayout()
        root.addLayout(self.footer_layout)
        self._refresh_footer()

    def _on_selector_changed(self, index: int) -> None:
        if 0 <= index < len(self.scenarios) and index != self.current_index:
            self._load_scenario(index)

    def _step_scenario(self, delta: int) -> None:
        next_idx = (self.current_index + delta) % len(self.scenarios)
        self.scenario_selector.setCurrentIndex(next_idx)

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.btn_play_pause.setText("Hervat" if self.paused else "Pauze")

    def _on_speed_changed(self) -> None:
        interval_ms, steps = self.speed_selector.currentData()
        self.steps_per_tick = steps
        self._timer.setInterval(interval_ms)

    def _load_scenario(self, index: int) -> None:
        self.current_index = index
        sc = self.scenarios[index]
        result = sc.reset()
        self.paused = False
        self.btn_play_pause.setText("Pauze")
        self.description_label.setText(f"{sc.scenario_title}: {sc.description}")
        self.file_label.setText(f"Bestand: {sc.file_label}")
        self._render_step(sc, result)
        self._refresh_group_status()

    def _on_tick(self) -> None:
        if self.paused:
            return
        sc = self.scenarios[self.current_index]
        if sc.done:
            return
        result = None
        for _ in range(self.steps_per_tick):
            result = sc.advance()
            if result.done:
                break
        if result is not None:
            self._render_step(sc, result)

    def _render_step(self, sc: RewardScenario, res: ScenarioStepResult) -> None:
        self.twin.update_observation_vector(res.observation)
        vel = xy_action_to_velocity_mps(res.action_xy)
        self.twin.update_sac_action(float(vel[0]), float(vel[1]))
        self.return_label.setText(
            f"Stap {sc.step_index}/{sc.max_steps} | Reward: {res.reward:+.4f} | Return: {res.episode_return:+.4f}"
        )
        self.status_label.setText(f"Status: {res.status_note}")
        self._update_component_bars(res.reward_components)

    def _update_component_bars(self, components: dict[str, float]) -> None:
        while self.components_layout.count() > 1:
            item = self.components_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for name, val in components.items():
            row = QWidget()
            row_layout = QVBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(2)

            lbl = QLabel(f"{name}: {val:+.4f}")
            lbl.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
            row_layout.addWidget(lbl)

            bar = QProgressBar()
            bar.setRange(0, 100)
            pct = min(100, max(4, int(round((abs(val) / 2.5) * 100))))
            bar.setValue(pct)
            bar.setTextVisible(False)
            color = "#54c977" if val >= 0 else "#e06c75"
            bar.setStyleSheet(
                f"QProgressBar::chunk {{ background-color: {color}; border-radius: 3px; }}"
            )
            row_layout.addWidget(bar)
            self.components_layout.insertWidget(self.components_layout.count() - 1, row)

    def _set_approval(self, state: str) -> None:
        group_id = self.scenarios[self.current_index].group_id
        self.approvals[group_id] = state
        self._refresh_group_status()
        self._refresh_footer()

    def _refresh_group_status(self) -> None:
        group_id = self.scenarios[self.current_index].group_id
        st = self.approvals.get(group_id)
        if st == "approved":
            self.group_status_label.setText("Status: GOEDGEKEURD ✓")
            self.group_status_label.setStyleSheet("color: #54c977; font-weight: bold;")
        elif st == "changes":
            self.group_status_label.setText("Status: AANPASSEN ✎")
            self.group_status_label.setStyleSheet("color: #e5c07b; font-weight: bold;")
        else:
            self.group_status_label.setText("Status: Nog te beoordelen")
            self.group_status_label.setStyleSheet("color: #88a096;")

    def _refresh_footer(self) -> None:
        while self.footer_layout.count():
            item = self.footer_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        unique_groups: list[tuple[str, str, int]] = []
        seen: set[str] = set()
        for idx, sc in enumerate(self.scenarios):
            if sc.group_id not in seen:
                seen.add(sc.group_id)
                unique_groups.append((sc.group_id, sc.group_title, idx))

        approved_count = sum(1 for gid, _, _ in unique_groups if self.approvals.get(gid) == "approved")
        self.approval_counter_label.setText(f"Goedgekeurd: {approved_count} / {len(unique_groups)}")

        for gid, title, first_idx in unique_groups:
            st = self.approvals.get(gid)
            badge = "✓ " if st == "approved" else "✎ " if st == "changes" else ""
            btn = QPushButton(f"{badge}{title}")
            if st == "approved":
                btn.setStyleSheet("background: #1d3c29; border-color: #4ea86d; color: #9be564;")
            elif st == "changes":
                btn.setStyleSheet("background: #3d3019; border-color: #c28e3a; color: #e5c07b;")
            btn.clicked.connect(lambda _checked=False, i=first_idx: self.scenario_selector.setCurrentIndex(i))
            self.footer_layout.addWidget(btn)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        for sc in self.scenarios:
            sc.close()
        super().closeEvent(event)


def run_visual_reward_review(test_summary: str = "") -> dict[str, str]:
    """Open the interactive PyQt5 reward simulation review window."""
    app = QApplication.instance() or QApplication(sys.argv)
    window = RewardSimulationReviewWindow(test_summary=test_summary)
    window.show()
    app.exec_()
    return dict(window.approvals)


if __name__ == "__main__":
    approvals = run_visual_reward_review()
    if approvals:
        print(json.dumps(approvals, indent=2))
