"""Shared coordinates and motion helpers for the state-specific opponents."""

from __future__ import annotations

import numpy as np

from core.coordinate_contract import (
    FIELD_LENGTH_M,
    FIELD_WIDTH_M,
    MALLET_PUCK_COLLISION_DISTANCE_M,
    ROBOT_LENGTH_BOUNDS_M,
    ROBOT_WIDTH_BOUNDS_M,
)


def clamp_target(target: np.ndarray) -> np.ndarray:
    point = np.asarray(target, dtype=np.float64).reshape(2)
    return np.asarray(
        [
            np.clip(point[0], ROBOT_LENGTH_BOUNDS_M[0], -0.0475),
            np.clip(point[1], ROBOT_WIDTH_BOUNDS_M[0], ROBOT_WIDTH_BOUNDS_M[1]),
        ],
        dtype=np.float64,
    )


def move_to(mallet: np.ndarray, target: np.ndarray) -> np.ndarray:
    error = clamp_target(target) - np.asarray(mallet, dtype=np.float64).reshape(2)
    return np.asarray(
        [np.clip(error[0] * 4.0, -1.2, 1.4), np.clip(error[1] * 4.0, -1.2, 1.2)],
        dtype=np.float64,
    )


def predict_crossing(puck: np.ndarray, velocity: np.ndarray, line_x: float) -> float:
    puck = np.asarray(puck, dtype=np.float64).reshape(2)
    velocity = np.asarray(velocity, dtype=np.float64).reshape(2)
    if velocity[0] >= -0.05 or puck[0] <= line_x:
        return float(puck[1])
    seconds = float(np.clip((line_x - puck[0]) / velocity[0], 0.0, 1.5))
    raw_y = float(puck[1] + velocity[1] * seconds)
    wall_limit = FIELD_WIDTH_M / 2.0 - 0.0365
    span = 2.0 * wall_limit
    shifted = (raw_y + wall_limit) % (2.0 * span)
    if shifted > span:
        shifted = 2.0 * span - shifted
    return float(shifted - wall_limit)


def behind_target(puck: np.ndarray, lateral_offset: float = 0.0) -> np.ndarray:
    puck = np.asarray(puck, dtype=np.float64).reshape(2)
    return clamp_target(
        np.asarray(
            [puck[0] - MALLET_PUCK_COLLISION_DISTANCE_M - 0.05,
             puck[1] + lateral_offset],
            dtype=np.float64,
        )
    )


def track_line(puck: np.ndarray, velocity: np.ndarray, line_x: float, mallet: np.ndarray) -> np.ndarray:
    target = clamp_target((line_x, predict_crossing(puck, velocity, line_x)))
    return move_to(mallet, target)
