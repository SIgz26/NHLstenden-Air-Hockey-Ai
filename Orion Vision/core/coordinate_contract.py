"""Shared physical dimensions, SI coordinates, observations, and H-bot actions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

TABLE_LENGTH_M = 1.94
TABLE_WIDTH_M = 1.02
FIELD_LENGTH_M = TABLE_LENGTH_M
FIELD_WIDTH_M = TABLE_WIDTH_M
GOAL_WIDTH_M = 0.25

MALLET_DIAMETER_M = 0.095
MALLET_RADIUS_M = MALLET_DIAMETER_M / 2.0
PUCK_DIAMETER_M = 0.073
PUCK_RADIUS_M = PUCK_DIAMETER_M / 2.0
MALLET_PUCK_COLLISION_DISTANCE_M = round(MALLET_RADIUS_M + PUCK_RADIUS_M, 12)

MALLET_DIAMETER_MM = MALLET_DIAMETER_M * 1000.0
MALLET_RADIUS_MM = MALLET_RADIUS_M * 1000.0
PUCK_DIAMETER_MM = PUCK_DIAMETER_M * 1000.0
PUCK_RADIUS_MM = PUCK_RADIUS_M * 1000.0
MALLET_PUCK_COLLISION_DISTANCE_MM = MALLET_PUCK_COLLISION_DISTANCE_M * 1000.0
GOAL_WIDTH_MM = GOAL_WIDTH_M * 1000.0

PUCK_MAX_SPEED_MPS = 5.0
MALLET_FORWARD_MAX_SPEED_MPS = 1.8
MALLET_REVERSE_MAX_SPEED_MPS = 1.5
MALLET_LATERAL_MAX_SPEED_MPS = 1.5
MALLET_MAX_ACCELERATION_MPS2 = 7.0
MOTOR_MAX_SPEED_MPS = 2.4
CONTROL_DT_S = 0.01
MAX_RELATIVE_SPEED_MPS = PUCK_MAX_SPEED_MPS + MOTOR_MAX_SPEED_MPS

# Dedicated low-speed profile for the puck-X alignment transfer experiment.
PUCK_X_ALIGNMENT_MAX_X_SPEED_MPS = 0.2
STAGED_SAC_MAX_AXIS_SPEED_MPS = 0.2
PUCK_X_ALIGNMENT_MAX_X_SPEED_500_MPS = 0.5
STAGED_SAC_MAX_AXIS_SPEED_500_MPS = 0.5

# Physical PLC travel and its safe play limits, in millimeters.
PLC_X_PHYSICAL_BOUNDS_MM = (-462.5, 462.5)
PLC_Y_PHYSICAL_BOUNDS_MM = (-20.0, 810.0)
PLC_X_BOUNDS_MM = (-442.5, 442.5)
PLC_Y_BOUNDS_MM = (0.0, 790.0)

# The NUC guards an additional 2 mm inside each safe PLC play limit.
NUC_X_BOUNDS_MM = (-440.5, 440.5)
NUC_Y_BOUNDS_MM = (2.0, 788.0)
PLC_Y_REAR_WALL_MM = PLC_Y_PHYSICAL_BOUNDS_MM[0]
PLC_Y_TABLE_CENTER_MM = PLC_Y_REAR_WALL_MM + TABLE_LENGTH_M * 500.0

# AI length is centered on the table and increases toward the opponent.
ROBOT_LENGTH_BOUNDS_M = (
    (NUC_Y_BOUNDS_MM[0] - PLC_Y_TABLE_CENTER_MM) / 1000.0,
    (NUC_Y_BOUNDS_MM[1] - PLC_Y_TABLE_CENTER_MM) / 1000.0,
)
ROBOT_WIDTH_BOUNDS_M = (
    NUC_X_BOUNDS_MM[0] / 1000.0,
    NUC_X_BOUNDS_MM[1] / 1000.0,
)
NUC_EDGE_DECEL_MPS2 = 8.0
NUC_EDGE_LATENCY_S = 0.04
NUC_EDGE_RECOVERY_KP = 8.0


def apply_nuc_edge_guard(
    pos_m: Sequence[float],
    vel_mps: Sequence[float],
    target_vel_mps: Sequence[float],
) -> np.ndarray:
    """Apply the shared NUC edge braking curve in [length, width] axes.

    The target vector keeps its direction while braking. Away from an edge,
    targets pass through unchanged. Outside the workspace, that axis receives
    a proportional recovery command toward the active workspace.
    """
    position = _vector2(pos_m, "pos_m")
    velocity = _vector2(vel_mps, "vel_mps")
    target = _vector2(target_vel_mps, "target_vel_mps")
    bounds = (ROBOT_LENGTH_BOUNDS_M, ROBOT_WIDTH_BOUNDS_M)
    guarded = target.copy()

    for axis, (low, high) in enumerate(bounds):
        coordinate = float(position[axis])
        if coordinate < low or coordinate > high:
            limit = low if coordinate < low else high
            error = limit - coordinate
            guarded[axis] = NUC_EDGE_RECOVERY_KP * error
            continue

        speed = float(target[axis])
        if speed < 0.0:
            distance = coordinate - low
        elif speed > 0.0:
            distance = high - coordinate
        else:
            continue

        if distance <= 0.0:
            if abs(speed) > 0.0:
                guarded[:] = 0.0
            continue
        braking_distance = speed * speed / (2.0 * NUC_EDGE_DECEL_MPS2)
        latency_distance = abs(float(velocity[axis])) * NUC_EDGE_LATENCY_S
        if distance < braking_distance + latency_distance:
            remaining_braking_distance = max(0.0, distance - latency_distance)
            axis_cap = float(
                np.sqrt(2.0 * NUC_EDGE_DECEL_MPS2 * remaining_braking_distance)
            )
            scale = min(1.0, axis_cap / abs(speed))
            guarded *= scale

    return guarded


def _vector2(values: Sequence[float], name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.shape != (2,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain two finite values")
    return vector


def physical_state_to_observation(
    puck_position_m: Sequence[float],
    puck_velocity_mps: Sequence[float],
    opponent_position_m: Sequence[float],
    robot_position_m: Sequence[float],
    robot_velocity_mps: Sequence[float],
) -> np.ndarray:
    """Convert SI states in [length, width] axes to the shared 12D vector.

    Positive width is PLC +X: right when viewed from behind our goal.
    """
    puck_position = _vector2(puck_position_m, "puck_position_m")
    puck_velocity = _vector2(puck_velocity_mps, "puck_velocity_mps")
    opponent_position = _vector2(opponent_position_m, "opponent_position_m")
    robot_position = _vector2(robot_position_m, "robot_position_m")
    robot_velocity = _vector2(robot_velocity_mps, "robot_velocity_mps")

    observation = np.asarray(
        [
            puck_position[0] / (FIELD_LENGTH_M / 2.0),
            puck_position[1] / (FIELD_WIDTH_M / 2.0),
            puck_velocity[0] / PUCK_MAX_SPEED_MPS,
            puck_velocity[1] / PUCK_MAX_SPEED_MPS,
            opponent_position[0] / (FIELD_LENGTH_M / 2.0),
            opponent_position[1] / (FIELD_WIDTH_M / 2.0),
            robot_position[0] / (FIELD_LENGTH_M / 2.0),
            robot_position[1] / (FIELD_WIDTH_M / 2.0),
            (puck_position[0] - robot_position[0]) / FIELD_LENGTH_M,
            (puck_position[1] - robot_position[1]) / FIELD_WIDTH_M,
            (puck_velocity[0] - robot_velocity[0]) / MAX_RELATIVE_SPEED_MPS,
            (puck_velocity[1] - robot_velocity[1]) / MAX_RELATIVE_SPEED_MPS,
        ],
        dtype=np.float32,
    )
    return np.clip(observation, -1.0, 1.0)


def physical_xy_state_to_observation(
    puck_position_m: Sequence[float],
    puck_velocity_mps: Sequence[float],
    opponent_position_m: Sequence[float],
    robot_position_m: Sequence[float],
    robot_velocity_mps: Sequence[float],
) -> np.ndarray:
    """Build the 12D policy observation in physical ``[X, Y]`` axis order.

    The physics helpers use ``[length, width]`` internally. Here X is table
    width (PLC X) and Y is table length (PLC Y), matching the physical table.
    """
    length_width = physical_state_to_observation(
        puck_position_m,
        puck_velocity_mps,
        opponent_position_m,
        robot_position_m,
        robot_velocity_mps,
    )
    # Swap every [length, width] pair into physical [X=width, Y=length].
    return length_width[[1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]].copy()


def limit_plc_velocity_mps(vx_mps: float, vy_mps: float) -> tuple[float, float]:
    """Apply signed PLC axis and coupled H-bot motor-speed limits in m/s."""
    velocity = _vector2((vx_mps, vy_mps), "PLC velocity")
    vx = float(np.clip(
        velocity[0],
        -MALLET_LATERAL_MAX_SPEED_MPS,
        MALLET_LATERAL_MAX_SPEED_MPS,
    ))
    vy_limit = (
        MALLET_FORWARD_MAX_SPEED_MPS
        if velocity[1] >= 0.0
        else MALLET_REVERSE_MAX_SPEED_MPS
    )
    vy = float(np.clip(velocity[1], -vy_limit, vy_limit))

    motor_speed = abs(vx) + abs(vy)
    if motor_speed > MOTOR_MAX_SPEED_MPS:
        scale = MOTOR_MAX_SPEED_MPS / motor_speed
        vx *= scale
        vy *= scale
    return vx, vy


def action_to_velocity_mps(action: Sequence[float]) -> np.ndarray:
    """Convert normalized [forward-length, lateral-width] action to SI velocity."""
    normalized_action = _vector2(action, "action")
    normalized_action = np.clip(normalized_action, -1.0, 1.0)
    max_length_speed = (
        MALLET_FORWARD_MAX_SPEED_MPS
        if normalized_action[0] >= 0.0
        else MALLET_REVERSE_MAX_SPEED_MPS
    )
    length_speed = float(normalized_action[0]) * max_length_speed
    width_speed = float(normalized_action[1]) * MALLET_LATERAL_MAX_SPEED_MPS

    plc_vx, plc_vy = limit_plc_velocity_mps(width_speed, length_speed)
    return np.asarray([plc_vy, plc_vx], dtype=np.float64)


def xy_action_to_velocity_mps(action: Sequence[float]) -> np.ndarray:
    """Convert normalized physical ``[X, Y]`` action to internal [length,width]."""
    action_xy = _vector2(action, "action")
    # Existing physics are [length, width] = physical [Y, X].
    return action_to_velocity_mps((action_xy[1], action_xy[0]))


def action_to_plc_velocity_mm_s(action: Sequence[float]) -> tuple[float, float]:
    """Convert normalized SAC action to bounded PLC (X, Y) targets in mm/s."""
    length_speed, width_speed = action_to_velocity_mps(action)
    return width_speed * 1000.0, length_speed * 1000.0


def xy_action_to_plc_velocity_mm_s(action: Sequence[float]) -> tuple[float, float]:
    """Map a normalized physical ``[X, Y]`` action to PLC ``(X, Y)`` mm/s."""
    action_xy = _vector2(action, "action")
    width_length_speed = action_to_velocity_mps(
        (action_xy[1], action_xy[0])
    )
    return float(width_length_speed[1] * 1000.0), float(width_length_speed[0] * 1000.0)


def puck_x_alignment_action_to_velocity_mps(action: Sequence[float]) -> np.ndarray:
    """Map alignment action to internal [length,width], capped at 0.2 m/s X.

    Physical Y/length is locked to zero for this task; physical X/width is
    bounded by the PLC's configured 200 mm/s test limit.
    """
    action_xy = np.clip(_vector2(action, "action"), -1.0, 1.0)
    width_speed = float(action_xy[0]) * PUCK_X_ALIGNMENT_MAX_X_SPEED_MPS
    return np.asarray((0.0, width_speed), dtype=np.float64)


def puck_x_alignment_action_to_plc_velocity_mm_s(
    action: Sequence[float],
) -> tuple[float, float]:
    """Map alignment action to PLC X/Y mm/s, with Y locked and X capped."""
    length_width_speed = puck_x_alignment_action_to_velocity_mps(action)
    return float(length_width_speed[1] * 1000.0), float(length_width_speed[0] * 1000.0)


def staged_sac_action_to_velocity_mps(action: Sequence[float]) -> np.ndarray:
    """Map staged-policy physical [X,Y] action to [length,width] at <=0.2 m/s."""
    action_xy = np.clip(_vector2(action, "action"), -1.0, 1.0)
    width_speed = float(action_xy[0]) * STAGED_SAC_MAX_AXIS_SPEED_MPS
    length_speed = float(action_xy[1]) * STAGED_SAC_MAX_AXIS_SPEED_MPS
    return np.asarray((length_speed, width_speed), dtype=np.float64)


def staged_sac_action_to_plc_velocity_mm_s(
    action: Sequence[float],
) -> tuple[float, float]:
    """Map staged physical [X,Y] action to bounded PLC X/Y targets in mm/s."""
    length_width_speed = staged_sac_action_to_velocity_mps(action)
    return float(length_width_speed[1] * 1000.0), float(length_width_speed[0] * 1000.0)


def puck_x_alignment_500_action_to_velocity_mps(
    action: Sequence[float],
) -> np.ndarray:
    """Map puck-X alignment action to [length,width] at up to 0.5 m/s X."""
    action_xy = np.clip(_vector2(action, "action"), -1.0, 1.0)
    width_speed = float(action_xy[0]) * PUCK_X_ALIGNMENT_MAX_X_SPEED_500_MPS
    return np.asarray((0.0, width_speed), dtype=np.float64)


def puck_x_alignment_500_action_to_plc_velocity_mm_s(
    action: Sequence[float],
) -> tuple[float, float]:
    """Map puck-X alignment action to PLC X/Y mm/s, with Y locked to zero."""
    length_width_speed = puck_x_alignment_500_action_to_velocity_mps(action)
    return float(length_width_speed[1] * 1000.0), float(length_width_speed[0] * 1000.0)


def staged_sac_500_action_to_velocity_mps(action: Sequence[float]) -> np.ndarray:
    """Map staged [X,Y] policy actions to [length,width], capped at 0.5 m/s."""
    action_xy = np.clip(_vector2(action, "action"), -1.0, 1.0)
    width_speed = float(action_xy[0]) * STAGED_SAC_MAX_AXIS_SPEED_500_MPS
    length_speed = float(action_xy[1]) * STAGED_SAC_MAX_AXIS_SPEED_500_MPS
    return np.asarray((length_speed, width_speed), dtype=np.float64)


def staged_sac_500_action_to_plc_velocity_mm_s(
    action: Sequence[float],
) -> tuple[float, float]:
    """Map staged [X,Y] actions to PLC X/Y mm/s, capped at 500 mm/s per axis."""
    length_width_speed = staged_sac_500_action_to_velocity_mps(action)
    return float(length_width_speed[1] * 1000.0), float(length_width_speed[0] * 1000.0)


def velocity_mps_to_action(velocity_mps: Sequence[float]) -> np.ndarray:
    """Map a feasible [length, width] SI velocity back to normalized action."""
    length_speed, width_speed = _vector2(velocity_mps, "velocity_mps")
    length_limit = (
        MALLET_FORWARD_MAX_SPEED_MPS
        if length_speed >= 0.0
        else MALLET_REVERSE_MAX_SPEED_MPS
    )
    return np.clip(
        np.asarray(
            [
                length_speed / length_limit,
                width_speed / MALLET_LATERAL_MAX_SPEED_MPS,
            ],
            dtype=np.float32,
        ),
        -1.0,
        1.0,
    )
