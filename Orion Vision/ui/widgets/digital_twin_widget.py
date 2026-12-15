"""Lightweight 2D air-hockey digital twin rendered with Qt's QPainter."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QFont,
    QPaintEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.coordinate_contract import (
    MALLET_DIAMETER_M as CONTRACT_MALLET_DIAMETER_M,
    MALLET_PUCK_COLLISION_DISTANCE_M as CONTRACT_MALLET_PUCK_COLLISION_DISTANCE_M,
    MALLET_RADIUS_M as CONTRACT_MALLET_RADIUS_M,
    PUCK_DIAMETER_M as CONTRACT_PUCK_DIAMETER_M,
    PUCK_RADIUS_M as CONTRACT_PUCK_RADIUS_M,
    GOAL_WIDTH_M as CONTRACT_GOAL_WIDTH_M,
    TABLE_LENGTH_M,
    TABLE_WIDTH_M,
)

if TYPE_CHECKING:
    from core.sim_bridge import SimBridge


class DigitalTwinWidget(QWidget):
    """Paint a schematic air-hockey field from a SimBridge observation.

    The widget polls the bridge on a GUI-thread timer (30 Hz by default),
    caches a copy of the latest vector, and schedules a lightweight repaint.
    The camera worker is never called from ``paintEvent``.

    Physical 12D observations use ``[X=width, Y=length]`` pairs. Legacy 8D
    observations are interpreted in the older table-axis order. All values
    are normalized to the range ``[-1, 1]``.
    """

    FIELD_WIDTH_MM = TABLE_LENGTH_M * 1000.0
    FIELD_DEPTH_MM = TABLE_WIDTH_M * 1000.0
    FIELD_ASPECT_RATIO = FIELD_WIDTH_MM / FIELD_DEPTH_MM
    # Attack-zone length along physical Y.
    ATTACK_FIELD_LENGTH_MM = 650.0
    # Distance from the robot-side end wall to the attack zone.
    ATTACK_FIELD_BACK_OFFSET_MM = 100.0
    # Strip between the attack zone and the table center line.
    HOLD_LINE_LENGTH_MM = (
        FIELD_WIDTH_MM / 2.0
        - ATTACK_FIELD_BACK_OFFSET_MM
        - ATTACK_FIELD_LENGTH_MM
    )
    # Separate distances from the X− and X+ side walls.
    ATTACK_FIELD_X_MINUS_OFFSET_MM = 100.0
    ATTACK_FIELD_X_PLUS_OFFSET_MM = 100.0
    MALLET_DIAMETER_M = CONTRACT_MALLET_DIAMETER_M
    MALLET_RADIUS_M = CONTRACT_MALLET_RADIUS_M
    PUCK_DIAMETER_M = CONTRACT_PUCK_DIAMETER_M
    PUCK_RADIUS_M = CONTRACT_PUCK_RADIUS_M
    MALLET_PUCK_COLLISION_DISTANCE_M = CONTRACT_MALLET_PUCK_COLLISION_DISTANCE_M
    GOAL_WIDTH_M = CONTRACT_GOAL_WIDTH_M
    CENTER_CIRCLE_RADIUS_RATIO = 0.12
    ACTION_PIXELS_PER_MPS = 100.0
    MIN_ACTION_VECTOR_PIXELS = 40.0
    MIN_VISIBLE_ACTION_MPS = 0.01
    manual_target_requested = pyqtSignal(float, float)

    def __init__(
        self,
        sim_bridge: SimBridge | None = None,
        refresh_hz: float = 30.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._sim_bridge: SimBridge | None = None
        self._external_observation = False
        self._observation = np.zeros(12, dtype=np.float32)
        self._sac_action: tuple[float, float] | None = None
        self._manual_control_enabled = False
        self._show_attack_field = False
        self._show_hold_line = False
        self._show_opponent_field = False
        self._show_back_wall_zone = False
        self._show_x_minus_wall_zone = False
        self._show_x_plus_wall_zone = False
        self._dragging_robot = False
        self._drag_offset = QPointF()
        self._manual_target_point: QPointF | None = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_observation)
        self.setMinimumSize(180, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.set_refresh_rate(refresh_hz)
        self.update_bridge(sim_bridge)
        self._timer.start()

    def set_refresh_rate(self, refresh_hz: float) -> None:
        """Set the display polling rate in hertz; default is 30 Hz."""
        if refresh_hz <= 0.0:
            raise ValueError("refresh_hz must be greater than zero")
        self._timer.setInterval(max(1, round(1000.0 / refresh_hz)))

    def update_bridge(self, sim_bridge: SimBridge | None) -> None:
        """Connect to a bridge, or clear the twin when passed ``None``."""
        self._sim_bridge = sim_bridge
        self._external_observation = False
        if sim_bridge is None:
            self._observation = np.zeros(12, dtype=np.float32)
        self._refresh_observation()

    def update_observation_vector(self, observation: np.ndarray) -> None:
        """Set an already-normalized observation, for simulated previews."""
        vector = np.asarray(observation, dtype=np.float32).reshape(-1)
        if vector.shape in {(8,), (12,)} and np.isfinite(vector).all():
            self._external_observation = True
            self._observation = vector.copy()
            self.update()

    def update_sac_action(self, length_velocity: float, width_velocity: float) -> None:
        """Update [length, width] target velocity and schedule the overlay paint."""
        if not np.isfinite((length_velocity, width_velocity)).all():
            return
        self._sac_action = (float(length_velocity), float(width_velocity))
        self.update()

    def set_manual_control_enabled(self, enabled: bool) -> None:
        """Enable mouse dragging of the mallet for the manual controller."""
        self._manual_control_enabled = bool(enabled)
        self._dragging_robot = False
        self._manual_target_point = None
        self.setMouseTracking(enabled)
        self.setCursor(Qt.OpenHandCursor if enabled else Qt.ArrowCursor)
        self.update()

    def set_field_overlay_visibility(
        self,
        attack_field: bool | None = None,
        opponent_field: bool | None = None,
        hold_line: bool | None = None,
    ) -> None:
        """Show or hide the attack, hold-line, and opponent field overlays."""
        if attack_field is not None:
            self._show_attack_field = bool(attack_field)
        if opponent_field is not None:
            self._show_opponent_field = bool(opponent_field)
        if hold_line is not None:
            self._show_hold_line = bool(hold_line)
        self.update()

    def set_wall_zone_visibility(
        self,
        back_wall: bool | None = None,
        x_minus_wall: bool | None = None,
        x_plus_wall: bool | None = None,
    ) -> None:
        """Show or hide the back and side-wall zones independently."""
        if back_wall is not None:
            self._show_back_wall_zone = bool(back_wall)
        if x_minus_wall is not None:
            self._show_x_minus_wall_zone = bool(x_minus_wall)
        if x_plus_wall is not None:
            self._show_x_plus_wall_zone = bool(x_plus_wall)
        self.update()

    def _table_target_from_point(
        self, point: QPointF, field: QRectF | None = None
    ) -> tuple[float, float] | None:
        """Convert a mouse position on the robot half into safe table mm."""
        bridge = self._sim_bridge
        field = field or self._field_rect()
        if (
            bridge is None
            or not bridge.physical_table_calibrated
            or field.width() <= 0.0
            or field.height() <= 0.0
        ):
            return None

        screen_x = float(
            np.clip(
                2.0 * (point.x() - field.left()) / field.width() - 1.0,
                -1.0,
                0.0,
            )
        )
        screen_y = float(
            np.clip(
                2.0 * (point.y() - field.top()) / field.height() - 1.0,
                -1.0,
                1.0,
            )
        )
        plc_x_span = bridge.PLC_X_BOUNDS_MM[1] - bridge.PLC_X_BOUNDS_MM[0]
        plc_y_span = bridge.PLC_Y_BOUNDS_MM[1] - bridge.PLC_Y_BOUNDS_MM[0]
        plc_target_y = (
            bridge.PLC_Y_BOUNDS_MM[0] + (screen_x + 1.0) * plc_y_span
        )
        return (
            screen_y * plc_x_span / 2.0,
            plc_target_y - bridge.PLC_Y_TABLE_CENTER_MM,
        )

    def mousePressEvent(self, event) -> None:
        if (
            self._manual_control_enabled
            and event.button() == Qt.LeftButton
            and self._sim_bridge is not None
            and self._sim_bridge.physical_table_calibrated
        ):
            field = self._field_rect()
            click = QPointF(event.pos())
            robot = self._robot_point(field)
            hit_radius = self._robot_marker_radius(field) * 1.8
            if (
                field.contains(click)
                and click.x() <= field.center().x()
                and np.hypot(click.x() - robot.x(), click.y() - robot.y())
                <= hit_radius
            ):
                self._dragging_robot = True
                self._drag_offset = robot - click
                self.setCursor(Qt.ClosedHandCursor)
                self._move_manual_target(click + self._drag_offset, field)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._manual_control_enabled and self._dragging_robot:
            self._move_manual_target(
                QPointF(event.pos()) + self._drag_offset,
                self._field_rect(),
            )
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging_robot and event.button() == Qt.LeftButton:
            if self._manual_control_enabled:
                self._move_manual_target(
                    QPointF(event.pos()) + self._drag_offset,
                    self._field_rect(),
                )
            self._dragging_robot = False
            if self._manual_control_enabled:
                self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _move_manual_target(self, point: QPointF, field: QRectF) -> None:
        target_point = QPointF(
            float(np.clip(point.x(), field.left(), field.center().x())),
            float(np.clip(point.y(), field.top(), field.bottom())),
        )
        target = self._table_target_from_point(target_point, field)
        if target is None:
            return
        self._manual_target_point = target_point
        self.manual_target_requested.emit(*target)
        self.update()

    def get_action_vector_endpoints(
        self, field: QRectF | None = None
    ) -> tuple[QPointF, QPointF, QPointF] | None:
        """Return screen-space endpoints for Vx, Vy, and resultant vectors.

        Each vector starts at the current robot center. Component arrows remain
        axis-aligned. Non-trivial vectors are given a minimum display length,
        preserving their direction while making small actions legible.
        """
        if self._sac_action is None:
            return None
        field = field or self._field_rect()
        if field.width() <= 0.0 or field.height() <= 0.0:
            return None

        robot_center = self._robot_point(field)
        length_velocity, width_velocity = self._sac_action

        length_arrow = self._visible_vector_length(length_velocity)
        width_arrow = self._visible_vector_length(width_velocity)
        result_speed = float(np.hypot(length_velocity, width_velocity))
        result_length = self._visible_vector_length(result_speed)

        length_endpoint = self._clip_to_field(
            field,
            QPointF(
                robot_center.x() + np.sign(length_velocity) * length_arrow,
                robot_center.y(),
            ),
        )
        width_endpoint = self._clip_to_field(
            field,
            QPointF(
                robot_center.x(),
                robot_center.y() + np.sign(width_velocity) * width_arrow,
            ),
        )

        result_direction_x = (
            length_velocity / result_speed if result_speed > 0.0 else 0.0
        )
        result_direction_y = (
            width_velocity / result_speed if result_speed > 0.0 else 0.0
        )
        resultant_endpoint = self._clip_to_field(
            field,
            QPointF(
                robot_center.x() + result_direction_x * result_length,
                robot_center.y() + result_direction_y * result_length,
            ),
        )
        return length_endpoint, width_endpoint, resultant_endpoint

    @classmethod
    def _visible_vector_length(cls, speed: float) -> float:
        """Scale an action into pixels with a minimum visible nonzero length."""
        magnitude = abs(float(speed))
        if magnitude < cls.MIN_VISIBLE_ACTION_MPS:
            return 0.0
        return max(magnitude * cls.ACTION_PIXELS_PER_MPS, cls.MIN_ACTION_VECTOR_PIXELS)

    @staticmethod
    def _clip_to_field(field: QRectF, point: QPointF) -> QPointF:
        return QPointF(
            float(np.clip(point.x(), field.left() + 2.0, field.right() - 2.0)),
            float(np.clip(point.y(), field.top() + 2.0, field.bottom() - 2.0)),
        )

    @staticmethod
    def _physical_radius_pixels(field: QRectF, radius_m: float) -> float:
        pixels_per_meter = min(
            field.width() / TABLE_LENGTH_M,
            field.height() / TABLE_WIDTH_M,
        )
        return radius_m * pixels_per_meter

    @classmethod
    def _robot_marker_radius(cls, field: QRectF) -> float:
        """Return the exact radius used by the painted robot mallet."""
        return cls._physical_radius_pixels(field, CONTRACT_MALLET_RADIUS_M)

    @classmethod
    def _puck_marker_radius(cls, field: QRectF) -> float:
        """Return the puck radius in pixels at the field's physical scale."""
        return cls._physical_radius_pixels(field, CONTRACT_PUCK_RADIUS_M)

    def _robot_point(self, field: QRectF) -> QPointF:
        """Map PLC-Y to screen X and PLC-X to screen Y, like the puck."""
        if self._observation.size == 12:
            robot_width, robot_length = map(float, self._observation[6:8])
        else:
            robot_width, robot_length = map(float, self._observation[6:8])
        return self._field_point(
            field,
            robot_length,
            -robot_width,
        )

    def get_action_endpoint_clearances(
        self, field: QRectF | None = None
    ) -> tuple[float, float, float] | None:
        """Return vector endpoint distances from robot center in screen pixels."""
        field = field or self._field_rect()
        endpoints = self.get_action_vector_endpoints(field)
        if endpoints is None:
            return None
        robot_center = self._robot_point(field)
        return tuple(
            float(np.hypot(point.x() - robot_center.x(), point.y() - robot_center.y()))
            for point in endpoints
        )

    def get_robot_action_target(self) -> tuple[float, float] | None:
        """Return the normalized resultant target using the rendered vector scale."""
        if self._sac_action is None:
            return None
        field = self._field_rect()
        endpoints = self.get_action_vector_endpoints(field)
        if endpoints is None:
            return None
        resultant_endpoint = endpoints[2]
        return (
            float(
                np.clip(
                    2.0 * (resultant_endpoint.x() - field.left()) / field.width()
                    - 1.0,
                    -1.0,
                    1.0,
                )
            ),
            float(
                np.clip(
                    2.0 * (resultant_endpoint.y() - field.center().y())
                    / field.height(),
                    -1.0,
                    1.0,
                )
            ),
        )

    def _refresh_observation(self) -> None:
        if self._sim_bridge is None:
            if not self._external_observation:
                self._observation = np.zeros(12, dtype=np.float32)
        else:
            observation = np.asarray(
                self._sim_bridge.get_observation_vector(), dtype=np.float32
            ).reshape(-1)
            if observation.size in (8, 12) and np.all(np.isfinite(observation)):
                self._observation = observation.copy()
        self.update()

    @staticmethod
    def _field_point(field: QRectF, x: float, y: float) -> QPointF:
        x = float(np.clip(x, -1.0, 1.0))
        y = float(np.clip(y, -1.0, 1.0))
        return QPointF(
            field.left() + (x + 1.0) * field.width() / 2.0,
            field.top() + (1.0 - y) * field.height() / 2.0,
        )

    def _puck_point(self, field: QRectF, puck_x: float, puck_y: float) -> QPointF:
        """Map physical Y (length) to screen X and physical X to screen Y."""
        if self._observation.size == 12:
            width, length = puck_x, puck_y
        else:
            width, length = puck_x, puck_y
        return self._field_point(field, x=length, y=-width)

    def _field_rect(self) -> QRectF:
        """Return a centered landscape field rectangle without stretching."""
        available = QRectF(self.rect()).adjusted(12.0, 12.0, -12.0, -12.0)
        if available.width() <= 0.0 or available.height() <= 0.0:
            return QRectF()

        aspect = self.FIELD_ASPECT_RATIO
        width = min(available.width(), available.height() * aspect)
        height = width / aspect
        return QRectF(
            available.center().x() - width / 2.0,
            available.center().y() - height / 2.0,
            width,
            height,
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw the field, puck velocity, and H-style robot using primitives."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#101715"))

        field = self._field_rect()
        if field.width() <= 0.0 or field.height() <= 0.0:
            painter.end()
            return

        painter.setPen(QPen(QColor("#8ab6a6"), 2.0))
        painter.setBrush(QColor("#172721"))
        painter.drawRoundedRect(field, 10.0, 10.0)

        if (
            self._show_attack_field
            or self._show_hold_line
            or self._show_opponent_field
            or self._show_back_wall_zone
            or self._show_x_minus_wall_zone
            or self._show_x_plus_wall_zone
        ):
            attack_width = (
                field.width() * self.ATTACK_FIELD_LENGTH_MM / self.FIELD_WIDTH_MM
            )
            back_offset = (
                field.width()
                * self.ATTACK_FIELD_BACK_OFFSET_MM
                / self.FIELD_WIDTH_MM
            )
            x_minus_offset = (
                field.height()
                * self.ATTACK_FIELD_X_MINUS_OFFSET_MM
                / self.FIELD_DEPTH_MM
            )
            x_plus_offset = (
                field.height()
                * self.ATTACK_FIELD_X_PLUS_OFFSET_MM
                / self.FIELD_DEPTH_MM
            )
            center_line_x = field.center().x()
            attack_left = min(field.left() + back_offset, center_line_x)
            attack_right = min(attack_left + attack_width, center_line_x)
            attack_rect = QRectF(
                attack_left,
                field.top(),
                attack_right - attack_left,
                field.height(),
            )
            hold_line_width = max(
                0.0,
                min(
                    center_line_x - attack_right,
                    field.width()
                    * self.HOLD_LINE_LENGTH_MM
                    / self.FIELD_WIDTH_MM,
                ),
            )
            hold_line_rect = QRectF(
                center_line_x - hold_line_width,
                field.top(),
                hold_line_width,
                field.height(),
            )
            defense_rect = QRectF(
                center_line_x, field.top(), field.width() / 2.0, field.height()
            )
            back_wall_rect = QRectF(
                field.left(), field.top(), back_offset, field.height()
            )
            x_minus_wall_rect = QRectF(
                field.left(),
                field.top(),
                center_line_x - field.left(),
                x_minus_offset,
            )
            x_plus_wall_rect = QRectF(
                field.left(),
                field.bottom() - x_plus_offset,
                center_line_x - field.left(),
                x_plus_offset,
            )
            rounded_clip = QPainterPath()
            rounded_clip.addRoundedRect(field, 10.0, 10.0)
            painter.save()
            painter.setClipPath(rounded_clip)
            if self._show_opponent_field:
                painter.fillRect(defense_rect, QColor(77, 156, 217, 38))
            if self._show_attack_field:
                painter.fillRect(attack_rect, QColor(56, 189, 138, 42))
            if self._show_hold_line:
                painter.fillRect(hold_line_rect, QColor(232, 198, 83, 34))
            if self._show_back_wall_zone:
                painter.fillRect(back_wall_rect, QColor(245, 180, 75, 92))
            if self._show_x_minus_wall_zone:
                painter.fillRect(x_minus_wall_rect, QColor(232, 106, 92, 82))
            if self._show_x_plus_wall_zone:
                painter.fillRect(x_plus_wall_rect, QColor(162, 124, 224, 82))
            painter.restore()
            painter.setPen(QPen(QColor("#8ab6a6"), 2.0))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(field, 10.0, 10.0)

            painter.save()
            painter.setFont(QFont(self.font().family(), 10, QFont.DemiBold))
            if self._show_attack_field:
                painter.setPen(QColor("#82e0b3"))
                painter.drawText(
                    QRectF(
                        attack_rect.left() + 8.0,
                        attack_rect.top() + attack_rect.height() * 0.20,
                        max(0.0, attack_rect.width() - 16.0),
                        24.0,
                    ),
                    Qt.AlignCenter,
                    "AANVALSVELD",
                )
            if self._show_hold_line and hold_line_rect.width() > 0.0:
                painter.setPen(QColor("#f2db8a"))
                painter.drawText(
                    hold_line_rect.adjusted(2.0, 0.0, -2.0, 0.0),
                    Qt.AlignCenter,
                    "HOLD_LINE",
                )
            if self._show_opponent_field:
                painter.setPen(QColor("#9ac9f0"))
                painter.drawText(
                    QRectF(
                        field.center().x() + 8.0,
                        field.top() + field.height() * 0.20,
                        field.width() / 2.0 - 16.0,
                        24.0,
                    ),
                    Qt.AlignCenter,
                    "VERDEDIGINGSVELD",
                )
            painter.setFont(QFont(self.font().family(), 8, QFont.DemiBold))
            if self._show_back_wall_zone:
                painter.setPen(QColor("#ffe0a6"))
                painter.save()
                painter.translate(back_wall_rect.center())
                painter.rotate(-90.0)
                vertical_back_label = QRectF(
                    -back_wall_rect.height() / 2.0,
                    -back_wall_rect.width() / 2.0,
                    back_wall_rect.height(),
                    back_wall_rect.width(),
                )
                painter.drawText(vertical_back_label, Qt.AlignCenter, "ACHTERWAND")
                painter.restore()
            if self._show_x_minus_wall_zone:
                painter.setPen(QColor("#ffd0c9"))
                painter.drawText(x_minus_wall_rect, Qt.AlignCenter, "ZIJWAND X−")
            if self._show_x_plus_wall_zone:
                painter.setPen(QColor("#e5d7ff"))
                painter.drawText(x_plus_wall_rect, Qt.AlignCenter, "ZIJWAND X+")
            painter.restore()

        center_x = field.center().x()
        painter.setPen(QPen(QColor("#527466"), 1.2))
        painter.drawLine(QPointF(center_x, field.top()), QPointF(center_x, field.bottom()))
        center_circle_radius = field.height() * self.CENTER_CIRCLE_RADIUS_RATIO
        painter.drawEllipse(
            QPointF(center_x, field.center().y()),
            center_circle_radius,
            center_circle_radius,
        )
        self._paint_custom_field_overlay(painter, field)

        observation_text = (
            f"Robot obs: [{self._observation[6]:.3f}, "
            f"{self._observation[7]:.3f}]"
        )
        status_lines = [observation_text]
        if self._sim_bridge is not None:
            plc_pose = self._sim_bridge._plc_robot_pose_mm
            if plc_pose is None:
                plc_text = "PLC: geen pose ontvangen"
            else:
                plc_text = f"PLC: X={plc_pose[0]:.1f}, Y={plc_pose[1]:.1f} mm"
            calibration = (
                "actief"
                if self._sim_bridge.physical_table_calibrated
                else "inactief"
            )
            status_lines.append(f"{plc_text} | tabelkalibratie: {calibration}")
        if self._manual_control_enabled:
            status_lines.append("Muisbesturing actief: sleep de mallet")

        painter.save()
        painter.setFont(QFont(self.font().family(), 8))
        painter.setPen(QColor("#9aafa7"))
        painter.drawText(
            QRectF(
                field.left() + 8.0,
                field.top() + 7.0,
                field.width() - 16.0,
                44.0,
            ),
            Qt.AlignLeft | Qt.AlignTop,
            "\n".join(status_lines),
        )
        painter.restore()

        goal_width = field.width() * 0.055
        goal_height = field.height() * (self.GOAL_WIDTH_M / TABLE_WIDTH_M)
        goal_y = field.center().y() - goal_height / 2.0
        painter.setPen(QPen(QColor("#d47b4a"), 3.0))
        painter.drawLine(QPointF(field.left(), goal_y), QPointF(field.left(), goal_y + goal_height))
        painter.drawLine(QPointF(field.left(), goal_y), QPointF(field.left() + goal_width, goal_y))
        painter.drawLine(QPointF(field.left(), goal_y + goal_height), QPointF(field.left() + goal_width, goal_y + goal_height))
        painter.drawLine(QPointF(field.right(), goal_y), QPointF(field.right(), goal_y + goal_height))
        painter.drawLine(QPointF(field.right() - goal_width, goal_y), QPointF(field.right(), goal_y))
        painter.drawLine(QPointF(field.right() - goal_width, goal_y + goal_height), QPointF(field.right(), goal_y + goal_height))

        painter.save()
        painter.setFont(QFont(self.font().family(), 8, QFont.DemiBold))
        painter.setPen(QColor("#b7e477"))
        painter.drawText(
            QRectF(field.center().x() - 70.0, field.top() + 2.0, 140.0, 15.0),
            Qt.AlignCenter,
            "Y+ → tegenstandersgoal",
        )
        painter.drawText(
            QRectF(field.right() - 34.0, field.top() + 2.0, 30.0, 15.0),
            Qt.AlignRight | Qt.AlignTop,
            "X−",
        )
        painter.drawText(
            QRectF(field.right() - 34.0, field.bottom() - 17.0, 30.0, 15.0),
            Qt.AlignRight | Qt.AlignBottom,
            "X+",
        )
        painter.restore()

        puck_x, puck_y, puck_vx, puck_vy = map(float, self._observation[:4])
        puck_center = self._puck_point(field, puck_x, puck_y)
        radius = self._puck_marker_radius(field)

        if self._sim_bridge is not None:
            trajectory = self._sim_bridge.predict_puck_trajectory()
            if len(trajectory) > 1:
                trajectory_line = QPolygonF()
                for point_x, point_y in trajectory:
                    trajectory_line.append(self._puck_point(field, point_x, point_y))
                painter.setBrush(Qt.NoBrush)
                painter.setPen(
                    QPen(QColor("#ffcf33"), 2.5, Qt.DashLine, Qt.RoundCap, Qt.RoundJoin)
                )
                painter.drawPolyline(trajectory_line)

                final_x, final_y = trajectory[-1]
                if abs(final_y + 1.0) <= 1e-6:
                    catch_point = self._puck_point(field, final_x, final_y)
                    self._draw_goal_marker(painter, catch_point)

        if self._sim_bridge is not None:
            opponent_vx, opponent_vy = self._sim_bridge.get_opponent_velocity()
            if abs(opponent_vx) + abs(opponent_vy) > 1e-5:
                opponent_x = float(self._observation[4])
                opponent_y = float(self._observation[5])
                projection_seconds = 0.25
                opponent_start = self._puck_point(field, opponent_x, opponent_y)
                opponent_end = self._puck_point(
                    field,
                    opponent_x + opponent_vx * projection_seconds,
                    opponent_y + opponent_vy * projection_seconds,
                )
                self._draw_action_vector(
                    painter,
                    opponent_start,
                    opponent_end,
                    QColor("#ed5968"),
                    label=None,
                    width=2.0,
                    style=Qt.DashLine,
                )

        velocity_end = self._puck_point(
            field,
            puck_x + puck_vx * 3.0,
            puck_y + puck_vy * 3.0,
        )
        painter.setPen(QPen(QColor("#ffd166"), 2.0, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(puck_center, velocity_end)
        self._draw_action_vector(
            painter,
            puck_center,
            velocity_end,
            QColor("#ffd166"),
            label=None,
            width=2.0,
        )

        painter.setPen(QPen(QColor("#fff0b3"), 1.5))
        painter.setBrush(QColor("#f4b942"))
        painter.drawEllipse(puck_center, radius, radius)

        opponent_center = self._puck_point(
            field, self._observation[4], self._observation[5]
        )
        opponent_radius = self._robot_marker_radius(field)
        painter.setPen(QPen(QColor("#ffb4a2"), 2.0))
        painter.setBrush(QColor("#d94f45"))
        painter.drawEllipse(opponent_center, opponent_radius, opponent_radius)

        robot_center = self._robot_point(field)
        robot_radius = self._robot_marker_radius(field)
        if self._manual_target_point is not None:
            painter.setPen(QPen(QColor("#f4b942"), 2.0, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(
                self._manual_target_point,
                robot_radius * 0.8,
                robot_radius * 0.8,
            )
        painter.setPen(QPen(QColor("#56cfe1"), 2.0))
        painter.setBrush(QColor(25, 91, 101, 180))
        painter.drawEllipse(robot_center, robot_radius, robot_radius)
        painter.setPen(QPen(QColor("#8be9f5"), 3.0, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(
            QPointF(robot_center.x() - robot_radius * 0.55, robot_center.y() - robot_radius * 0.45),
            QPointF(robot_center.x() - robot_radius * 0.55, robot_center.y() + robot_radius * 0.45),
        )
        painter.drawLine(
            QPointF(robot_center.x() + robot_radius * 0.55, robot_center.y() - robot_radius * 0.45),
            QPointF(robot_center.x() + robot_radius * 0.55, robot_center.y() + robot_radius * 0.45),
        )
        painter.drawLine(
            QPointF(robot_center.x() - robot_radius * 0.55, robot_center.y()),
            QPointF(robot_center.x() + robot_radius * 0.55, robot_center.y()),
        )
        if self._sac_action is not None:
            vx, vy = self._sac_action
            painter.setPen(QPen(QColor("#c4d2cb"), 1.0))
            painter.drawText(
                QRectF(field.left() + 8.0, field.bottom() - 24.0, field.width() - 16.0, 18.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"Vy/length: {vx:.2f} m/s | Vx/width: {vy:.2f} m/s",
            )

        action_endpoints = self.get_action_vector_endpoints(field)
        if action_endpoints is not None and self._sac_action is not None:
            vx_endpoint, vy_endpoint, target_center = action_endpoints
            self._draw_action_vector(
                painter,
                robot_center,
                vx_endpoint,
                QColor("#f25f5c"),
                "Vy",
                label_offset=(7.0, -9.0),
                width=3.0,
            )
            self._draw_action_vector(
                painter,
                robot_center,
                vy_endpoint,
                QColor("#70d687"),
                "Vx",
                label_offset=(8.0, 13.0),
                width=3.0,
            )
            self._draw_action_vector(
                painter,
                robot_center,
                target_center,
                QColor("#ffb000"),
                None,
                width=3.0,
            )
            target_radius = max(4.0, min(field.width(), field.height()) * 0.025)
            painter.setPen(QPen(QColor("#fff2a6"), 2.0))
            painter.setBrush(QColor("#ffb000"))
            painter.drawEllipse(target_center, target_radius, target_radius)
        painter.end()

    def _paint_custom_field_overlay(self, painter: QPainter, field: QRectF) -> None:
        """Hook for field-specific overlays drawn beneath the moving markers."""
        del painter, field

    @staticmethod
    def _draw_action_vector(
        painter: QPainter,
        start: QPointF,
        end: QPointF,
        color: QColor,
        label: str | None,
        vertical_offset: float = 0.0,
        label_offset: tuple[float, float] = (0.0, -6.0),
        width: float = 2.5,
        style: Qt.PenStyle = Qt.SolidLine,
    ) -> None:
        """Draw a colored vector with a filled triangular head and optional label."""
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        length = float(np.hypot(dx, dy))
        if length < 2.0:
            return

        ux, uy = dx / length, dy / length
        head_length = min(10.0, max(6.0, length * 0.35))
        half_width = head_length * 0.55
        base_x = end.x() - ux * head_length
        base_y = end.y() - uy * head_length
        left = QPointF(base_x - uy * half_width, base_y + ux * half_width)
        right = QPointF(base_x + uy * half_width, base_y - ux * half_width)

        painter.setPen(QPen(color, width, style, Qt.RoundCap))
        painter.drawLine(start, QPointF(base_x, base_y))
        painter.setPen(QPen(color, 1.0))
        painter.setBrush(color)
        arrow_head = QPolygonF()
        arrow_head.append(end)
        arrow_head.append(left)
        arrow_head.append(right)
        painter.drawPolygon(arrow_head)

        if label:
            label_point = QPointF(
                end.x() + label_offset[0],
                end.y() + vertical_offset + label_offset[1],
            )
            painter.setPen(QPen(QColor("#080b0a"), 4.0))
            painter.setBrush(Qt.NoBrush)
            for offset_x, offset_y in (
                (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0),
                (-1.0, -1.0), (1.0, 1.0),
            ):
                painter.drawText(
                    QPointF(label_point.x() + offset_x, label_point.y() + offset_y),
                    label,
                )
            painter.setPen(QPen(color, 1.0))
            painter.drawText(label_point, label)

    @staticmethod
    def _draw_goal_marker(painter: QPainter, point: QPointF) -> None:
        """Draw a small crosshair at the predicted robot-side intercept."""
        painter.setPen(QPen(QColor("#fff2a6"), 2.0, Qt.SolidLine, Qt.RoundCap))
        painter.setBrush(QColor("#ffcf33"))
        painter.drawEllipse(point, 6.0, 6.0)
        painter.drawLine(QPointF(point.x() - 10.0, point.y()), QPointF(point.x() + 10.0, point.y()))
        painter.drawLine(QPointF(point.x(), point.y() - 10.0), QPointF(point.x(), point.y() + 10.0))


class DigitalTwinWindow(QDialog):
    """Resizable standalone window containing the live digital twin."""

    def __init__(self, sim_bridge: SimBridge | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Orion Vision | Air Hockey Digital Twin")
        self.resize(960, 540)
        self.setMinimumSize(720, 420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.twin_widget = DigitalTwinWidget(sim_bridge, parent=self)
        controls = QHBoxLayout()
        controls.setContentsMargins(12, 8, 12, 4)
        self.field_overlays_toggle = QCheckBox("Toon alle veldvakken")
        self.field_overlays_toggle.setChecked(True)
        self.field_overlays_toggle.toggled.connect(
            self._set_all_field_overlays_visible
        )
        controls.addWidget(self.field_overlays_toggle)
        controls.addStretch(1)
        layout.addLayout(controls)
        self._set_all_field_overlays_visible(True)
        layout.addWidget(self.twin_widget)

    def _set_all_field_overlays_visible(self, visible: bool) -> None:
        """Toggle attack, hold-line, defense, and all wall zones together."""
        self.twin_widget.set_field_overlay_visibility(
            attack_field=visible, opponent_field=visible, hold_line=visible
        )
        self.twin_widget.set_wall_zone_visibility(
            back_wall=visible,
            x_minus_wall=visible,
            x_plus_wall=visible,
        )

    def update_bridge(self, sim_bridge: SimBridge | None) -> None:
        """Set the live worker bridge shown in this window."""
        self.twin_widget.update_bridge(sim_bridge)

    def update_sac_action(self, length_velocity: float, width_velocity: float) -> None:
        """Forward [length, width] SAC target velocity to the twin widget."""
        self.twin_widget.update_sac_action(length_velocity, width_velocity)
