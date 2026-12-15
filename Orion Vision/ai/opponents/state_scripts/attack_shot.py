"""Drive through a puck toward the opposite goal."""

from __future__ import annotations

import numpy as np

from ai.opponents.base_opponent import BaseOpponent
from core.coordinate_contract import MALLET_PUCK_COLLISION_DISTANCE_M


class AttackShotStateOpponent(BaseOpponent):
    def get_action(self, puck_pos: np.ndarray, puck_vel: np.ndarray, opponent_pos: np.ndarray,
                   field_length: float, field_width: float, mallet_radius: float) -> np.ndarray:
        del puck_vel, field_width, mallet_radius
        puck = np.asarray(puck_pos, dtype=np.float64).reshape(2)
        mallet = np.asarray(opponent_pos, dtype=np.float64).reshape(2)
        goal = np.asarray([float(field_length) / 2.0, 0.0], dtype=np.float64)
        direction = goal - puck
        direction /= max(float(np.linalg.norm(direction)), 1e-6)
        contact = puck - direction * (MALLET_PUCK_COLLISION_DISTANCE_M * 0.5)
        lateral = float(np.clip((contact[1] - mallet[1]) * 6.0 + direction[1] * 0.6, -1.85, 1.85))
        return np.asarray([1.0, lateral], dtype=np.float64)


class RicochetShotStateOpponent(BaseOpponent):
    """Aanvaller die via een wandkaatsing (ricochet op X- of X+) op doel schiet."""

    def get_action(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        opponent_pos: np.ndarray,
        field_length: float,
        field_width: float,
        mallet_radius: float,
    ) -> np.ndarray:
        del puck_vel
        puck = np.asarray(puck_pos, dtype=np.float64).reshape(2)
        mallet = np.asarray(opponent_pos, dtype=np.float64).reshape(2)

        half_length = float(field_length) / 2.0
        half_width = float(field_width) / 2.0
        puck_radius = max(0.02, MALLET_PUCK_COLLISION_DISTANCE_M - float(mallet_radius))

        # Huidige lijn van mallet naar puck (waar gaat de puck heen als we nu slaan?)
        mallet_to_puck = puck - mallet
        m2p_norm = float(np.linalg.norm(mallet_to_puck))
        current_line_dir = (
            mallet_to_puck / m2p_norm
            if m2p_norm > 1e-6
            else np.array([1.0, 0.0], dtype=np.float64)
        )

        # Evalueer beide zijwanden (X- boven en X+ onder) via een gespiegeld doel
        best_dir: np.ndarray | None = None
        best_score = -1e9

        for wall_sign in (-1.0, 1.0):
            wall_y = wall_sign * (half_width - puck_radius)
            mirrored_goal = np.array([half_length, 2.0 * wall_y], dtype=np.float64)

            shot_vec = mirrored_goal - puck
            shot_dist = float(np.linalg.norm(shot_vec))
            if shot_dist < 1e-6:
                continue
            shot_dir = shot_vec / shot_dist

            # Check of de puck vooruit gaat en de wand raakt vóór de achterlijn
            if shot_dir[0] <= 0.25 or abs(shot_dir[1]) < 1e-4:
                continue
            t_wall = (wall_y - puck[1]) / shot_dir[1]
            bounce_x = puck[0] + shot_dir[0] * t_wall
            if not (puck[0] + 0.04 < bounce_x < half_length - 0.08):
                continue

            # Score op basis van hoe goed de lijn (mallet -> puck) al op deze wandrichting ligt
            alignment = float(np.dot(current_line_dir, shot_dir))
            contact_candidate = puck - shot_dir * MALLET_PUCK_COLLISION_DISTANCE_M
            lateral_dist = abs(float(contact_candidate[1] - mallet[1]))
            score = alignment * 1.5 - lateral_dist * 2.0

            if score > best_score:
                best_score = score
                best_dir = shot_dir

        # Fallback naar direct schot als geen enkele wandhoek haalbaar is (bijv. heel dicht bij doel)
        if best_dir is None:
            goal = np.array([half_length, 0.0], dtype=np.float64)
            fallback = goal - puck
            best_dir = fallback / max(float(np.linalg.norm(fallback)), 1e-6)

        # Veiligheid: als de mallet vóór de puck staat, eerst zijwaarts om de puck heen
        clearance = MALLET_PUCK_COLLISION_DISTANCE_M + 0.03
        if mallet[0] > puck[0] - clearance * 0.4 and abs(mallet[1] - puck[1]) < clearance:
            avoid_sign = -1.0 if puck[1] >= 0.0 else 1.0
            lateral = float(np.clip(avoid_sign * 0.85, -1.0, 1.0))
            return np.asarray([-0.35, lateral], dtype=np.float64)

        # Exact raakpunt achter de puck op de lijn (wand -> gespiegeld doel)
        contact = puck - best_dir * MALLET_PUCK_COLLISION_DISTANCE_M
        lateral_error = float(contact[1] - mallet[1])
        long_error = float(contact[0] - mallet[0])

        # Eerst zijwaarts op de schietlijn komen voordat we vol doorhalen
        if abs(lateral_error) > 0.025 and long_error > 0.02:
            forward = float(np.clip(long_error * 3.0, 0.25, 0.55))
            lateral = float(np.clip(lateral_error * 8.0, -1.0, 1.0))
        else:
            forward = 1.0
            lateral = float(
                np.clip(lateral_error * 8.0 + best_dir[1] * 0.85, -1.0, 1.0)
            )

        return np.asarray([forward, lateral], dtype=np.float64)