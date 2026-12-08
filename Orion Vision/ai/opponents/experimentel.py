"""Ontvang-en-slag opponent: neemt zacht aan, slaat hard uit, houdt de puck uit de hoeken.

Gebouwd op dezelfde contracten als SimpleStrikerOpponent:
    - lengte-as loodrecht op de middenlijn (middenlijn = 0.0 m,
      eigen achterwand = +0.7358 m), breedte-as evenwijdig aan de middenlijn
    - get_action() geeft een gewenste snelheidsvector [v_length, v_width] in m/s
    - alle commando's gaan door dezelfde acceleratieramp die de H-bot aankan

Toestandsmachine
    HOME           wacht achterin, volgt de puck licht in de breedte
    RECEIVE        puck komt op ons af -> meeveren om de snelheid te doden (aannemen)
    SETTLE         puck ligt stil voor het blad -> exact uitlijnen op de puck
    STRIKE         uitgelijnd -> CHARGE_AND_SNAP vol gas door de puck heen
    TURN           puck ligt achter de mallet -> eromheen lopen en alsnog vrijspelen
    CORNER_RESCUE  puck zit vast tegen de zijwand -> diagonaal uit de hoek slaan
    RECOVER        terugvallen naar de wachtlijn

Prioriteit: CORNER_RESCUE > TURN > reguliere machine, zodat de puck nooit
klem komt te zitten in een hoek of achter de mallet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow this file to be started directly from an editor or terminal as well as
# imported through ``ai.opponents`` by the application.
if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))

from core.coordinate_contract import (
    CONTROL_DT_S as CONTRACT_CONTROL_DT_S,
    MALLET_FORWARD_MAX_SPEED_MPS,
    MALLET_LATERAL_MAX_SPEED_MPS,
    MALLET_MAX_ACCELERATION_MPS2,
    MALLET_REVERSE_MAX_SPEED_MPS,
    PUCK_RADIUS_M as CONTRACT_PUCK_RADIUS_M,
)
if __package__ in {None, ""}:
    from ai.opponents.base_opponent import BaseOpponent
else:
    from .base_opponent import BaseOpponent


class ReceiveStrikerOpponent(BaseOpponent):
    """Neemt de puck zacht aan, slaat daarna hard uit en vermijdt hoek-vastlopers."""

    # Slagvorm (zelfde opties als SimpleStrikerOpponent):
    # - "CHARGE_AND_SNAP": eerst uitlijnen in breedte, dan recht naar voren uithalen
    # - "DIRECT_THROUGH" : een vloeiende vector diagonaal door de puck heen
    STRIKE_STYLE = "CHARGE_AND_SNAP"
    AIM_AT_GOAL = True  # True = richten op (-0.97, 0.0), False = recht vooruit

    # ------------------------------------------------------------------
    # Werkruimte (meters vanaf middenlijn = 0.0; eigen achterwand = +0.7358)
    # ------------------------------------------------------------------
    HOME_LENGTH_M = 0.52          # Wachtpositie (kortere aanloop dan 0.56 -> sneller aannemen)
    MIN_LENGTH_M = 0.11           # Voorste grens (veilig voor de remzone bij de middenlijn)
    MAX_LENGTH_M = 0.66           # Achterste grens
    MAX_WIDTH_M = 0.42            # Zijwaartse grens

    # ------------------------------------------------------------------
    # Aannemen (RECEIVE / SETTLE)
    # ------------------------------------------------------------------
    RECEIVE_SPEED_THRESHOLD_MPS = 0.30   # Puck komt harder dan dit op ons af -> aannemen
    RECEIVE_RANGE_M = 0.42               # Alleen aannemen binnen deze afstand
    RECEIVE_LOOKAHEAD_S = 0.10           # Voorspelt het breedte-interceptiepunt
    CUSHION_FACTOR = 0.55                # 1.0 = perfect meeveren, lager = agressiever dempen
    SETTLE_SPEED_MPS = 0.30              # Puck geldt als "aangenomen" onder deze snelheid

    # ------------------------------------------------------------------
    # Slag (STRIKE)
    # ------------------------------------------------------------------
    STRIKE_ZONE_MIN_LENGTH_M = 0.08
    STRIKE_ZONE_MAX_LENGTH_M = 0.56
    PUCK_FRONT_CLEARANCE_M = 0.025       # Puck moet minstens 2.5 cm voor de mallet liggen
    FOLLOW_THROUGH_M = 0.50              # Hoe ver de slag voorbij de puck doorloopt
    SNAP_WIDTH_TOLERANCE_M = 0.018       # Strakker dan SimpleStriker (0.035) -> hardere slag
    LOOKAHEAD_TIME_S = 0.10

    # ------------------------------------------------------------------
    # Hoek- en vastloperbeveiliging (CORNER_RESCUE / TURN / slag-bias)
    # ------------------------------------------------------------------
    CORNER_WIDTH_MARGIN_M = 0.11         # |breedte| > grens - dit => puck "tegen de wand"
    CORNER_LENGTH_SPAN_M = 0.36          # Hoekzone loopt van de middenlijn tot hier
    STUCK_SPEED_MPS = 0.25               # Puck "vast" als trager dan dit in de hoekzone
    STUCK_TIME_S = 0.15                  # ... gedurende deze tijd
    RESCUE_INWARD_M = 0.35               # Rescue-doel ligt zoveel meter richting het midden
    WALL_BIAS_M = 0.18                   # Maximale binnenwaartse bias van een normale slag
    BEHIND_CLEARANCE_M = 0.005           # Puck telt als "achter ons" voorbij dit gat

    # ------------------------------------------------------------------
    # Snelheden en acceleratie (veilig voor de tandriemen)
    # ------------------------------------------------------------------
    HOME_SPEED_MPS = MALLET_REVERSE_MAX_SPEED_MPS
    ALIGN_SPEED_MPS = MALLET_LATERAL_MAX_SPEED_MPS
    STRIKE_FORWARD_SPEED_MPS = MALLET_FORWARD_MAX_SPEED_MPS
    STRIKE_SIDE_SPEED_MPS = MALLET_LATERAL_MAX_SPEED_MPS
    RECEIVE_MAX_SPEED_MPS = MALLET_REVERSE_MAX_SPEED_MPS
    RESCUE_SPEED_MPS = 0.75 * MALLET_FORWARD_MAX_SPEED_MPS  # zachter: controle boven kracht
    MAX_ACCEL_MPS2 = MALLET_MAX_ACCELERATION_MPS2
    CONTROL_DT_S = CONTRACT_CONTROL_DT_S

    HOME_TRACK_GAIN = 0.45               # 0.0 = stil wachten, hoger = puck sterker volgen
    PUCK_RADIUS_M = CONTRACT_PUCK_RADIUS_M

    MODES = ("HOME", "RECEIVE", "SETTLE", "STRIKE", "TURN", "CORNER_RESCUE", "RECOVER")

    def __init__(self) -> None:
        self.mode = "HOME"
        self._strike_target: np.ndarray | None = None
        self._prev_velocity = np.zeros(2, dtype=np.float64)
        self._prev_mallet_pos: np.ndarray | None = None
        self._stuck_timer_s = 0.0

    # ------------------------------------------------------------------
    # Hoofd-API
    # ------------------------------------------------------------------
    def get_action(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        opponent_pos: np.ndarray,
        field_length: float,
        field_width: float,
        mallet_radius: float,
    ) -> np.ndarray:
        del field_length
        puck_pos = np.asarray(puck_pos, dtype=np.float64)
        puck_vel = np.asarray(puck_vel, dtype=np.float64)
        opponent_pos = np.asarray(opponent_pos, dtype=np.float64)

        puck_length, puck_width = float(puck_pos[0]), float(puck_pos[1])
        puck_v_len, puck_v_wid = float(puck_vel[0]), float(puck_vel[1])
        puck_speed = float(np.linalg.norm(puck_vel))

        width_limit = min(self.MAX_WIDTH_M, field_width / 2.0 - mallet_radius)
        mallet_length = float(np.clip(opponent_pos[0], self.MIN_LENGTH_M, self.MAX_LENGTH_M))
        mallet_width = float(np.clip(opponent_pos[1], -width_limit, width_limit))
        current = np.asarray([mallet_length, mallet_width], dtype=np.float64)

        # Reset snelheidsramp bij simulatie-reset
        if (
            self._prev_mallet_pos is not None
            and float(np.linalg.norm(current - self._prev_mallet_pos)) > 0.15
        ):
            self._prev_velocity = np.zeros(2, dtype=np.float64)
            self.mode = "HOME"
            self._stuck_timer_s = 0.0
            self._strike_target = None
        self._prev_mallet_pos = current.copy()

        # Korte voorspelling zodat we niet achter een bewegende puck aan slaan
        pred_length = puck_length + puck_v_len * self.LOOKAHEAD_TIME_S
        pred_width = float(
            np.clip(puck_width + puck_v_wid * self.LOOKAHEAD_TIME_S, -width_limit, width_limit)
        )

        # --- Detecties -------------------------------------------------
        near_side_wall = abs(pred_width) >= width_limit - self.CORNER_WIDTH_MARGIN_M
        in_corner_zone = near_side_wall and 0.0 <= pred_length <= self.CORNER_LENGTH_SPAN_M
        stuck_now = in_corner_zone and puck_speed < self.STUCK_SPEED_MPS
        self._stuck_timer_s = self._stuck_timer_s + self.CONTROL_DT_S if stuck_now else 0.0
        puck_stuck = self._stuck_timer_s >= self.STUCK_TIME_S

        puck_in_front_zone = (
            self.STRIKE_ZONE_MIN_LENGTH_M <= pred_length <= self.STRIKE_ZONE_MAX_LENGTH_M
            and pred_length < mallet_length - self.PUCK_FRONT_CLEARANCE_M
            and abs(pred_width) <= width_limit
        )
        gap = float(np.linalg.norm(current - np.asarray([puck_length, puck_width])))
        puck_incoming = (
            puck_v_len > self.RECEIVE_SPEED_THRESHOLD_MPS
            and puck_length < mallet_length
            and (mallet_length - puck_length) <= self.RECEIVE_RANGE_M
        )
        puck_at_blade = gap < mallet_radius + self.PUCK_RADIUS_M + 0.03 and puck_speed < 1.2
        puck_behind_us = (
            puck_length > mallet_length + self.BEHIND_CLEARANCE_M
            and puck_length <= self.MAX_LENGTH_M + self.PUCK_RADIUS_M + 0.02
            and puck_length > self.MIN_LENGTH_M
            and puck_speed < 1.2
        )
        turn_done = puck_length < mallet_length - self.PUCK_FRONT_CLEARANCE_M - 0.02

        # --- Toestandsmachine (prioriteit: CORNER_RESCUE > TURN > regulier) ---
        if self.mode == "STRIKE":
            puck_hit_away = puck_v_len < -0.35 or puck_length < self.STRIKE_ZONE_MIN_LENGTH_M
            puck_passed_us = puck_length > mallet_length + 0.02
            reached_end = (
                self._strike_target is not None
                and mallet_length <= self._strike_target[0] + 0.015
            )
            if puck_hit_away or puck_passed_us or reached_end:
                self.mode = "RECOVER"
                self._strike_target = None
        elif puck_stuck:
            self.mode = "CORNER_RESCUE"
            self._strike_target = None
        elif self.mode == "TURN":
            if turn_done or not puck_behind_us:
                if puck_in_front_zone and puck_speed < self.SETTLE_SPEED_MPS:
                    self.mode = "SETTLE"
                else:
                    self.mode = "HOME"
        elif puck_behind_us:
            self.mode = "TURN"
            self._strike_target = None
        elif self.mode == "CORNER_RESCUE":
            left_wall_zone = abs(puck_width) < width_limit - self.CORNER_WIDTH_MARGIN_M - 0.03
            shot_away = puck_v_len < -0.40
            crossed_center = puck_length < 0.03
            if shot_away or crossed_center:
                self.mode = "RECOVER"
                self._strike_target = None
            elif left_wall_zone and puck_speed < 0.45:
                self.mode = "SETTLE" if puck_speed < self.SETTLE_SPEED_MPS else "HOME"
            elif puck_behind_us:
                self.mode = "TURN"
        elif self.mode == "HOME":
            if puck_incoming:
                self.mode = "RECEIVE"
            elif puck_in_front_zone:
                self.mode = "STRIKE"
                self._strike_target = self._compute_strike_target(
                    pred_length, pred_width, width_limit, mallet_radius
                )
        elif self.mode == "RECEIVE":
            if puck_at_blade or puck_speed < self.SETTLE_SPEED_MPS * 0.8:
                self.mode = "SETTLE"
            elif not puck_incoming and not puck_at_blade:
                self.mode = "STRIKE" if puck_in_front_zone else "HOME"
        elif self.mode == "SETTLE":
            aligned = abs(mallet_width - puck_width) <= self.SNAP_WIDTH_TOLERANCE_M * 1.6
            settled = puck_speed < 0.35 and puck_length < mallet_length
            if settled and aligned and puck_in_front_zone:
                self.mode = "STRIKE"
                self._strike_target = self._compute_strike_target(
                    puck_length, puck_width, width_limit, mallet_radius
                )
            elif puck_incoming:
                self.mode = "RECEIVE"
            elif puck_length > mallet_length + 0.05:
                self.mode = "HOME"
        elif self.mode == "RECOVER":
            if mallet_length >= self.HOME_LENGTH_M - 0.03:
                self.mode = "HOME"

        # --- Gewenste snelheid per modus -------------------------------
        if self.mode == "STRIKE":
            desired_vel = self._compute_strike_velocity(
                current, pred_length, pred_width, width_limit, mallet_radius
            )
        elif self.mode == "RECEIVE":
            desired_vel = self._compute_receive_velocity(
                current, puck_pos, puck_vel, width_limit, mallet_radius
            )
        elif self.mode == "SETTLE":
            desired_vel = self._compute_settle_velocity(
                current, puck_pos, width_limit, mallet_radius
            )
        elif self.mode == "CORNER_RESCUE":
            desired_vel = self._compute_rescue_velocity(
                current, puck_pos, width_limit, mallet_radius
            )
        elif self.mode == "TURN":
            desired_vel = self._compute_turn_velocity(
                current, puck_pos, width_limit, mallet_radius
            )
        else:  # HOME / RECOVER: rustig terug naar de wachtlijn
            idle_width = float(
                np.clip(puck_width * self.HOME_TRACK_GAIN, -width_limit * 0.6, width_limit * 0.6)
            )
            home_target = np.asarray([self.HOME_LENGTH_M, idle_width], dtype=np.float64)
            desired_vel = (home_target - current) * 4.5
            speed = float(np.linalg.norm(desired_vel))
            if speed > self.HOME_SPEED_MPS:
                desired_vel *= self.HOME_SPEED_MPS / speed

        ramped = self._ramp_velocity(desired_vel)
        self._prev_velocity = ramped
        return ramped

    # ------------------------------------------------------------------
    # Aannemen
    # ------------------------------------------------------------------
    def _compute_receive_velocity(
        self,
        current: np.ndarray,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        width_limit: float,
        mallet_radius: float,
    ) -> np.ndarray:
        """Vangt de puck op door mee te veren: de relatieve snelheid gaat richting nul."""
        puck_length, puck_width = float(puck_pos[0]), float(puck_pos[1])
        puck_v_len, puck_v_wid = float(puck_vel[0]), float(puck_vel[1])
        contact_len = puck_length + mallet_radius + self.PUCK_RADIUS_M

        # 1) Meveren in de lengte: neem een deel van de puck-snelheid over
        cushion = np.clip(puck_v_len * self.CUSHION_FACTOR, 0.0, self.RECEIVE_MAX_SPEED_MPS)
        # 2) Blijf op contact-afstand achter de puck (te dichtbij -> extra wijken)
        spacing_error = current[0] - contact_len
        spacing_vel = np.clip(-spacing_error * 5.0, -0.25, self.RECEIVE_MAX_SPEED_MPS)
        v_len = float(np.clip(cushion + spacing_vel, -0.25, self.RECEIVE_MAX_SPEED_MPS))
        # 3) Nooit verder achteruit dan de werkruimte toestaat
        if current[0] >= self.MAX_LENGTH_M - 0.02:
            v_len = min(v_len, 0.0)

        # Breedte: lijn uit op het voorspelde interceptiepunt (met wand-clip)
        time_to_blade = (current[0] - puck_length) / max(puck_v_len, 1e-3)
        lookahead = float(min(max(time_to_blade, 0.0), 0.5))
        intercept_width = float(
            np.clip(puck_width + puck_v_wid * lookahead, -width_limit, width_limit)
        )
        width_error = intercept_width - current[1]
        v_wid = float(np.clip(width_error * 8.0, -self.ALIGN_SPEED_MPS, self.ALIGN_SPEED_MPS))
        return np.asarray([v_len, v_wid], dtype=np.float64)

    def _compute_settle_velocity(
        self,
        current: np.ndarray,
        puck_pos: np.ndarray,
        width_limit: float,
        mallet_radius: float,
    ) -> np.ndarray:
        """Houdt zacht contact en lijnt exact uit zodat de volgende slag vol kan."""
        puck_length = float(puck_pos[0])
        puck_width = float(np.clip(puck_pos[1], -width_limit, width_limit))
        # Blijf op blad-afstand achter de puck, zodat hij stil voor ons ligt
        desired_length = puck_length + mallet_radius + self.PUCK_RADIUS_M + 0.006
        v_len = float(np.clip((desired_length - current[0]) * 5.0, -0.30, 0.35))
        if current[0] >= self.MAX_LENGTH_M - 0.02:
            v_len = min(v_len, 0.0)
        width_error = puck_width - current[1]
        v_wid = float(
            np.clip(width_error * 7.0, -self.ALIGN_SPEED_MPS * 0.6, self.ALIGN_SPEED_MPS * 0.6)
        )
        return np.asarray([v_len, v_wid], dtype=np.float64)

    # ------------------------------------------------------------------
    # Slag
    # ------------------------------------------------------------------
    def _compute_strike_target(
        self,
        puck_length: float,
        puck_width: float,
        width_limit: float,
        mallet_radius: float,
    ) -> np.ndarray:
        """Eindpunt (follow-through) voorbij de puck, met binnenwaartse bias bij de wand."""
        contact_offset = mallet_radius + self.PUCK_RADIUS_M
        target_length = float(
            np.clip(puck_length - self.FOLLOW_THROUGH_M, self.MIN_LENGTH_M, self.MAX_LENGTH_M)
        )
        puck_width = float(np.clip(puck_width, -width_limit, width_limit))

        if not self.AIM_AT_GOAL:
            target_width = puck_width
        else:
            # Richt door het middelpunt van de puck richting het doel (-0.97, 0.0)
            goal = np.asarray([-0.97, 0.0], dtype=np.float64)
            shot_dir = goal - np.asarray([puck_length, puck_width], dtype=np.float64)
            norm = float(np.linalg.norm(shot_dir))
            if norm > 1e-6:
                shot_dir /= norm
                contact_center = np.asarray([puck_length, puck_width]) - shot_dir * contact_offset
                slope = shot_dir[1] / min(shot_dir[0], -1e-6)
                target_width = contact_center[1] + slope * (target_length - contact_center[0])
            else:
                target_width = puck_width

        # Hoekbeveiliging: ligt de puck dicht bij de wand, trek het doel richting midden.
        # Zo duwt de follow-through de puck nooit tegen (of langs) de wand de hoek in.
        overshoot = abs(puck_width) - (width_limit - self.CORNER_WIDTH_MARGIN_M)
        if overshoot > 0.0:
            strength = min(overshoot / self.CORNER_WIDTH_MARGIN_M, 1.0)
            target_width += -float(np.sign(puck_width)) * strength * self.WALL_BIAS_M

        target_width = float(np.clip(target_width, -width_limit, width_limit))
        return np.asarray([target_length, target_width], dtype=np.float64)

    def _compute_strike_velocity(
        self,
        current: np.ndarray,
        pred_length: float,
        pred_width: float,
        width_limit: float,
        mallet_radius: float,
    ) -> np.ndarray:
        """Constante doorslag-snelheid richting het doel i.p.v. vroegtijdig af te remmen."""
        target = self._compute_strike_target(pred_length, pred_width, width_limit, mallet_radius)
        self._strike_target = target
        if self.STRIKE_STYLE == "CHARGE_AND_SNAP":
            width_error = target[1] - current[1]
            # Fase A: eerst op de juiste breedte komen terwijl we achterin blijven
            if abs(width_error) > self.SNAP_WIDTH_TOLERANCE_M and current[0] > pred_length + 0.10:
                v_len = (self.HOME_LENGTH_M - current[0]) * 4.0
                v_wid = np.clip(width_error * 9.0, -self.ALIGN_SPEED_MPS, self.ALIGN_SPEED_MPS)
                return np.asarray([v_len, v_wid], dtype=np.float64)
            # Fase B: uitgelijnd -> vol gas recht door de puck heen
            v_len = -self.STRIKE_FORWARD_SPEED_MPS
            v_wid = np.clip(width_error * 6.0, -0.35, 0.35)
            return np.asarray([v_len, v_wid], dtype=np.float64)
        # DIRECT_THROUGH: een vloeiende vector met constante slagsnelheid door het raakpunt
        delta = target - current
        dist = float(np.linalg.norm(delta))
        if dist < 1e-6:
            return np.zeros(2, dtype=np.float64)
        direction = delta / dist
        v_len = direction[0] * self.STRIKE_FORWARD_SPEED_MPS
        v_wid = direction[1] * self.STRIKE_SIDE_SPEED_MPS
        return np.asarray([v_len, v_wid], dtype=np.float64)

    # ------------------------------------------------------------------
    # Hoek- en vastloperbeveiliging
    # ------------------------------------------------------------------
    def _compute_rescue_velocity(
        self,
        current: np.ndarray,
        puck_pos: np.ndarray,
        width_limit: float,
        mallet_radius: float,
    ) -> np.ndarray:
        """Benadert de puck via de achterwand-kant en slaat hem diagonaal uit de hoek."""
        puck_length = float(puck_pos[0])
        puck_width = float(np.clip(puck_pos[1], -width_limit, width_limit))
        contact_offset = mallet_radius + self.PUCK_RADIUS_M

        # Doel: diagonaal weg van de wand, richting het midden van het veld
        target_width = float(
            np.clip(
                puck_width - float(np.sign(puck_width)) * self.RESCUE_INWARD_M,
                -width_limit * 0.5,
                width_limit * 0.5,
            )
        )
        # NB: niet clampen — de richting mag richting middenlijn wijzen; alleen het
        # fysieke raakpunt van de mallet wordt hieronder naar de werkruimte geclamped.
        target_length = puck_length - 0.12
        shot_dir = np.asarray([target_length - puck_length, target_width - puck_width])
        norm = float(np.linalg.norm(shot_dir))
        if norm < 1e-6:
            shot_dir = np.asarray([-1.0, -float(np.sign(puck_width))], dtype=np.float64)
            norm = float(np.linalg.norm(shot_dir))
        shot_dir /= norm

        # Raakpunt achter de puck, zodat we hem NOOIT dieper de hoek in duwen
        contact_center = np.asarray([puck_length, puck_width], dtype=np.float64) - \
            shot_dir * contact_offset
        contact_center[0] = float(np.clip(contact_center[0], self.MIN_LENGTH_M, self.MAX_LENGTH_M))
        contact_center[1] = float(np.clip(contact_center[1], -width_limit, width_limit))

        behind = current[0] >= puck_length + contact_offset * 0.6
        if not behind:
            # Eerst via een veilige boog achter de puck komen (niet langs de wand schuren)
            detour = np.asarray(
                [max(puck_length + 0.22, self.HOME_LENGTH_M), puck_width * 0.4],
                dtype=np.float64,
            )
            delta = detour - current
        else:
            delta = contact_center - current

        dist = float(np.linalg.norm(delta))
        if dist < 1e-4:
            # Sta op het raakpunt -> sla!
            v_len = shot_dir[0] * self.RESCUE_SPEED_MPS
            v_wid = float(
                np.clip(shot_dir[1] * self.RESCUE_SPEED_MPS,
                        -self.STRIKE_SIDE_SPEED_MPS, self.STRIKE_SIDE_SPEED_MPS)
            )
            return np.asarray([v_len, v_wid], dtype=np.float64)

        direction = delta / dist
        v_len = direction[0] * self.RESCUE_SPEED_MPS
        v_wid = float(
            np.clip(direction[1] * self.STRIKE_SIDE_SPEED_MPS,
                    -self.STRIKE_SIDE_SPEED_MPS, self.STRIKE_SIDE_SPEED_MPS)
        )
        return np.asarray([v_len, v_wid], dtype=np.float64)

    def _compute_turn_velocity(
        self,
        current: np.ndarray,
        puck_pos: np.ndarray,
        width_limit: float,
        mallet_radius: float,
    ) -> np.ndarray:
        """Loopt om de puck heen (via de vrije kant) en duwt hem daarna uit de achterzone."""
        puck_length = float(puck_pos[0])
        puck_width = float(np.clip(puck_pos[1], -width_limit, width_limit))
        contact_offset = mallet_radius + self.PUCK_RADIUS_M

        lateral_gap = current[1] - puck_width
        clear_side = abs(lateral_gap) > contact_offset + 0.02
        behind = current[0] > puck_length + contact_offset * 0.75

        if not clear_side:
            # Kies de kant met de meeste ruimte (meestal richting het midden)
            side = -float(np.sign(puck_width)) if abs(puck_width) > 0.02 else 1.0
            target = np.asarray(
                [
                    float(np.clip(puck_length - 0.02, self.MIN_LENGTH_M, self.MAX_LENGTH_M)),
                    float(np.clip(puck_width + side * (contact_offset + 0.05),
                                  -width_limit, width_limit)),
                ],
                dtype=np.float64,
            )
            speed = self.ALIGN_SPEED_MPS
        elif not behind:
            # Zijwaarts vrij -> schuif achter de puck
            target = np.asarray(
                [
                    float(np.clip(puck_length + contact_offset + 0.01,
                                  self.MIN_LENGTH_M, self.MAX_LENGTH_M)),
                    puck_width,
                ],
                dtype=np.float64,
            )
            speed = self.RESCUE_SPEED_MPS
        else:
            # Achter de puck -> duw hem diagonaal weg van wand en achterwand
            inward = float(
                np.clip(
                    puck_width - float(np.sign(puck_width)) * self.RESCUE_INWARD_M,
                    -width_limit * 0.6,
                    width_limit * 0.6,
                )
            )
            push_dir = np.asarray(
                [(puck_length - 0.30) - current[0], inward - current[1]], dtype=np.float64
            )
            norm = float(np.linalg.norm(push_dir))
            if norm < 1e-4:
                return np.zeros(2, dtype=np.float64)
            push_dir /= norm
            v_len = push_dir[0] * self.RESCUE_SPEED_MPS
            v_wid = float(
                np.clip(push_dir[1] * self.STRIKE_SIDE_SPEED_MPS,
                        -self.STRIKE_SIDE_SPEED_MPS, self.STRIKE_SIDE_SPEED_MPS)
            )
            return np.asarray([v_len, v_wid], dtype=np.float64)

        delta = target - current
        dist = float(np.linalg.norm(delta))
        if dist < 1e-4:
            return np.zeros(2, dtype=np.float64)
        direction = delta / dist
        v_len = direction[0] * speed
        v_wid = float(
            np.clip(direction[1] * self.ALIGN_SPEED_MPS,
                    -self.ALIGN_SPEED_MPS, self.ALIGN_SPEED_MPS)
        )
        return np.asarray([v_len, v_wid], dtype=np.float64)

    # ------------------------------------------------------------------
    # Veiligheid
    # ------------------------------------------------------------------
    def _ramp_velocity(self, desired_velocity: np.ndarray) -> np.ndarray:
        """Vloeiende acceleratieramp zonder plotselinge snelheidssprongen."""
        max_delta = self.MAX_ACCEL_MPS2 * self.CONTROL_DT_S
        delta = desired_velocity - self._prev_velocity
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm > max_delta > 0.0:
            delta *= max_delta / delta_norm
        velocity = self._prev_velocity + delta
        vx = float(np.clip(velocity[0], -self.STRIKE_FORWARD_SPEED_MPS, self.RECEIVE_MAX_SPEED_MPS))
        vy = float(np.clip(velocity[1], -self.STRIKE_SIDE_SPEED_MPS, self.STRIKE_SIDE_SPEED_MPS))
        return np.asarray([vx, vy], dtype=np.float64)


# Achterwaarts-compatibele aliassen (zelfde patroon als bij SimpleStrikerOpponent).
CornerSafeStrikerOpponent = ReceiveStrikerOpponent
ReceiveAndStrikeOpponent = ReceiveStrikerOpponent
