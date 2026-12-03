import numpy as np
from .base_opponent import BaseOpponent
from core.coordinate_contract import PUCK_RADIUS_M as CONTRACT_PUCK_RADIUS_M

class BasicHit(BaseOpponent):
    """Lijnt uit achter de puck en slaat hem recht vooruit."""

    MAX_SPEED = 0.7 #in m/s, max. snelheid van de mallet
    ALIGN_GAIN = 5.0 # in 1/s, hoe snel de mallet uitlijnt achter de puck
    HIT_DISTANCE = 0.12 # in m, afstand tot de puck waarop de mallet moet slaan

    def get_action(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        opponent_pos: np.ndarray,
        field_length: float,
        field_width: float,
        mallet_radius: float,
    ) -> np.ndarray:
        puck = np.asarray(puck_pos, dtype=np.float64)
        mallet = np.asarray(opponent_pos, dtype=np.float64)

        half_length = field_length / 2.0
        width_limit = max(0.0, field_width / 2.0 - mallet_radius)

        # Positieve lengte wijst naar de eigen goal; achter de puck is dus +lengte.
        behind_puck = np.asarray(
            [puck[0] + mallet_radius + 0.021,
             np.clip(puck[1], -width_limit, width_limit)],
            dtype=np.float64,
        )
        behind_puck[0] = np.clip(
            behind_puck[0], mallet_radius, half_length - mallet_radius
        )

        # Alleen aanvallen wanneer de puck vóór de mallet ligt, op de eigen helft.
        puck_is_in_front = 0.0 <= puck[0] < mallet[0]
        if not puck_is_in_front:
            home = np.asarray(
                [half_length * 0.72,
                 np.clip(puck[1] * 0.35, -width_limit * 0.6, width_limit * 0.6)],
                dtype=np.float64,
            )
            return np.clip((home - mallet) * self.ALIGN_GAIN, -self.MAX_SPEED, self.MAX_SPEED)

        # Eerst op de breedte uitlijnen achter de puck, daarna recht door de puck slaan.
        if np.linalg.norm(behind_puck - mallet) > self.HIT_DISTANCE:
            desired_velocity = (behind_puck - mallet) * self.ALIGN_GAIN
        else:
            desired_velocity = np.asarray([-self.MAX_SPEED, 0.0], dtype=np.float64)

        return np.clip(desired_velocity, -self.MAX_SPEED, self.MAX_SPEED)


