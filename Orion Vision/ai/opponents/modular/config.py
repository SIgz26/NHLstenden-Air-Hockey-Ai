"""Tunable, measured drive and behavior facts for the modular opponent."""

from dataclasses import dataclass


@dataclass
class ModularConfig:
    """Safety facts and behavior thresholds, expressed in SI units."""

    max_speed: float = 0.95
    accel_planning: float = 12.0
    plc_edge_margin_m: float = 0.020
    python_edge_margin_m: float = 0.020
    watchdog_timeout_s: float = 0.400
    puck_radius_m: float = 0.0365
    default_mallet_radius_m: float = 0.0475
    defend_line_from_goal_m: float = 0.04
    puck_prediction_time_s: float = 0.50
    max_prediction_time_s: float = 0.90
    goal_half_width_m: float = 0.100
    high_puck_speed_mps: float = 1.25
    receive_prediction_s: float = 0.50
    receive_impact_window_m: float = 0.10
    receive_damping_distance_m: float = 0.055
    slow_puck_speed_mps: float = 0.12
    corner_margin_m: float = 0.12
    corner_waypoint_offset_m: float = 0.10
    strike_min_speed_mps: float = 0.15
    strike_standoff_m: float = 0.11
    strike_hit_duration_s: float = 0.22
    strike_hit_detection_speed_mps: float = 0.35
    state_min_dwell_s: float = 0.15
    kp: float = 8.0
    kd: float = 0.20
    target_tolerance_m: float = 0.035

