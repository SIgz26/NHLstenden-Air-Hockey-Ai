"""CornerAwareStrikerOpponent - aannemen, de hoek ontwijken, hard slaan.

Drop-in vervanger voor ``SimpleStrikerOpponent``: dezelfde
``get_action(...)``-signatuur, dezelfde imports uit
``core.coordinate_contract`` en dezelfde terug-naar-huis logica.
De bestaande naam ``StrikerDefenderOpponent`` blijft werken.

Wat er anders is dan SimpleStrikerOpponent
-----------------------------------------
1. RECEIVE   De mallet gaat vóór de puck staan en beweegt mee, zodat de
              puck met circa 0,5 m/s in plaats van 1,8 m/s wordt aangenomen.
              De puck doodt tegen de mallet en ligt klaar voor de slag.
2. STRIKE    CHARGE_AND_SNAP met wind-up: breedte uitzetten, terugtrekken
              tot WINDUP_M achter de puck, daarna vol vermogen met
              FOLLOW_THROUGH_M door de puck heen.
3. ESCAPE    Ligt of dreigt de puck in een hoek, dan gaat de mallet eerst
              áchter de puck staan (aan onze kant, dus dieper dan de puck)
              en duwt hem richting de middenlijn. De lijn door de beide
              middelpunten wijst daardoor altijd uit de hoek.
4. Anti-vastloop
              Een stall-watchdog voor de puck én een bail-out voor de
              mallet zelf als die toch in een hoekschijf belandt.

Waarom preventie de enige echte oplossing is: een puck die volledig in de
fillet van een hoek rust, ligt zo diep dat de mallet er nergens achter kan
komen (het contactpunt ligt buiten het bereik). Het werkgebied is daarom zo
gekozen dat de mallet wél achter de puck kan komen zodra hij er nog 1 tot
2 cm ruimte voor heeft - en daarom wordt de hoek voorspeld en afgesneden
vóórdat de puck daar landt.
"""
from __future__ import annotations

import numpy as np

from core.coordinate_contract import (
    CONTROL_DT_S as CONTRACT_CONTROL_DT_S,
    MALLET_FORWARD_MAX_SPEED_MPS,
    MALLET_LATERAL_MAX_SPEED_MPS,
    MALLET_MAX_ACCELERATION_MPS2,
    MALLET_REVERSE_MAX_SPEED_MPS,
    PUCK_RADIUS_M as CONTRACT_PUCK_RADIUS_M,
)
from .base_opponent import BaseOpponent


class CornerAwareStrikerOpponent(BaseOpponent):
    """Wacht achterin, neemt de puck af, graaart hoeken uit en slaat hard."""

    # Kies slagvorm om te testen op de tafel:
    # - "CHARGE_AND_SNAP": eerst uitlijnen + wind-up, dan recht naar voren uithalen
    # - "DIRECT_THROUGH" : één vloeiende vector door de puck heen
    STRIKE_STYLE = "CHARGE_AND_SNAP"
    AIM_AT_GOAL = True  # False = recht vooruit, True = richten op (-GOAL_X_ABS_M, 0.0)

    # --- Werkruimte (meters vanaf de middenlijn = 0.0; eigen achterwand = +0.7358) ---
    HOME_LENGTH_M = 0.56          # Wachtpositie achterin (geeft aanloopruimte)
    MIN_LENGTH_M = 0.11           # Voorste grens van de normale werkruimte
    MAX_LENGTH_M = 0.66           # Achterste grens van de normale werkruimte
    MAX_WIDTH_M = 0.42            # Zijwaartse grens
    OWN_BACK_WALL_M = 0.7358      # Eigen achterwand in gecentreerde coordinaten
    GOAL_X_ABS_M = 0.97           # Afstand van het midden tot het tegenstandersdoel
    GOAL_HALF_WIDTH_M = 0.167     # goal_width 0.3345 / 2

    # --- Hoeken ---
    FILLET_M = 0.10               # Straal van de afgeronde hoek op de tafel
    CORNER_RADIUS_M = 0.17        # Hoekschijf rond het tafelhoekpunt
    WALL_BAND_M = 0.02            # Mallet houdt dit van de wand, behalve bij redding

    # --- Aannemen (RECEIVE) ---
    INCOMING_MPS = 0.35           # Puck nadert onze achterwand met deze snelheid
    RECEIVE_SPEED_MPS = 0.85      # Plafond op de aannamesnelheid
    RECEIVE_GAIN = 3.0            # Dichtlopen op het aannamepunt
    RECEIVE_MATCH = 0.80          # Meebewegen met de puck (energie eruit halen)
    CUSHION_EXTRA_M = 0.02        # Extra ruimte tussen mallet en puck
    SETTLED_MPS = 0.45            # Puck is rustig genoeg om terug te slaan
    RECEIVE_MAX_TIME_S = 0.60     # Niet eindeloos blijven aanname

    # --- Slag ---
    WINDUP_M = 0.22               # Run-up achter de puck vóór het uithalen
    FOLLOW_THROUGH_M = 0.30       # Hoe ver voorbij de puck de slag doorloopt
    SNAP_WIDTH_TOLERANCE_M = 0.035
    STRIKE_ZONE_MIN_LENGTH_M = 0.08
    STRIKE_ZONE_MAX_LENGTH_M = 0.54
    PUCK_FRONT_CLEARANCE_M = 0.03

    # --- Hoekredding / anti-vastloop ---
    ESCAPE_PUSH_M = 0.30          # Follow-through richting de middenlijn
    ESCAPE_SPEED_MPS = MALLET_FORWARD_MAX_SPEED_MPS * 0.7
    STALL_SPEED_MPS = 0.25        # Puck is "stil"
    STALL_TIME_S = 0.40           # En blijft stil zo lang
    LOOKAHEAD_TIME_S = 0.12       # Voorspelt waar de puck zo is
    HOME_TRACK_GAIN = 0.35        # 0.0 = stil in het midden, 0.35 = volgt licht

    # --- Snelheden & acceleratie (veilig voor tandriemen) ---
    HOME_SPEED_MPS = MALLET_REVERSE_MAX_SPEED_MPS
    ALIGN_SPEED_MPS = MALLET_LATERAL_MAX_SPEED_MPS
    STRIKE_FORWARD_SPEED_MPS = MALLET_FORWARD_MAX_SPEED_MPS
    STRIKE_SIDE_SPEED_MPS = MALLET_LATERAL_MAX_SPEED_MPS
    MAX_ACCEL_MPS2 = MALLET_MAX_ACCELERATION_MPS2
    CONTROL_DT_S = CONTRACT_CONTROL_DT_S
    PUCK_RADIUS_M = CONTRACT_PUCK_RADIUS_M

    def __init__(self) -> None:
        # HOME -> RECEIVE -> STRIKE -> RECOVER, met ESCAPE als redding ervoor
        self.mode = "HOME"
        self._target: np.ndarray | None = None
        self._escape_phase = 0      # 0 = achter de puck komen, 1 = erdoor duwen
        self._mode_time = 0.0
        self._stall_time = 0.0
        self._touched = False
        self._prev_velocity = np.zeros(2, dtype=np.float64)
        self._prev_mallet_pos: np.ndarray | None = None
        self.stats = {"receive": 0, "strike": 0, "escape": 0, "corner_seen": 0}

    # ------------------------------------------------------------------ #
    def get_action(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        opponent_pos: np.ndarray,
        field_length: float,
        field_width: float,
        mallet_radius: float,
    ) -> np.ndarray:
        """Geeft de gewenste malletsnelheid terug (2,), gerampd tegen accel."""
        puck_pos = np.asarray(puck_pos, dtype=np.float64)
        puck_vel = np.asarray(puck_vel, dtype=np.float64)
        opponent_pos = np.asarray(opponent_pos, dtype=np.float64)

        half_width = field_width / 2.0
        back_wall = float(np.clip(self.OWN_BACK_WALL_M, 0.0, field_length / 2.0 - mallet_radius))
        width_limit = min(self.MAX_WIDTH_M, half_width - mallet_radius)
        contact = mallet_radius + self.PUCK_RADIUS_M
        x_lo = -back_wall + mallet_radius
        x_hi = back_wall - mallet_radius

        current = np.array(
            [
                float(np.clip(opponent_pos[0], x_lo, x_hi)),
                float(np.clip(opponent_pos[1], -width_limit, width_limit)),
            ],
            dtype=np.float64,
        )

        # Simulatie-reset herkennen: snelheidsramp en modus opnieuw opbouwen.
        if self._prev_mallet_pos is not None and float(np.linalg.norm(current - self._prev_mallet_pos)) > 0.15:
            self._prev_velocity = np.zeros(2, dtype=np.float64)
            self.mode = "HOME"
            self._target = None
            self._escape_phase = 0
            self._stall_time = 0.0
            self._mode_time = 0.0
        self._prev_mallet_pos = current.copy()
        self._mode_time += self.CONTROL_DT_S

        # --- Voorspelling, dreiging en stall-watchdog -------------------
        pred = np.array(
            [
                puck_pos[0] + puck_vel[0] * self.LOOKAHEAD_TIME_S,
                float(np.clip(puck_pos[1] + puck_vel[1] * self.LOOKAHEAD_TIME_S, -width_limit, width_limit)),
            ],
            dtype=np.float64,
        )
        puck_speed = float(np.linalg.norm(puck_vel))
        own_half = bool(puck_pos[0] > 0.0)
        in_corner = own_half and self._corner_distance(puck_pos, back_wall, half_width) < self.CORNER_RADIUS_M
        corner_threat = own_half and self._corner_distance(pred, back_wall, half_width) < self.CORNER_RADIUS_M
        if in_corner and puck_speed < 1.5:
            self.stats["corner_seen"] += 1

        if puck_speed < self.STALL_SPEED_MPS and puck_pos[0] > 0.02 and abs(puck_pos[1]) < width_limit:
            self._stall_time += self.CONTROL_DT_S
        else:
            self._stall_time = 0.0
        stalled = self._stall_time >= self.STALL_TIME_S

        incoming = bool(puck_vel[0] > self.INCOMING_MPS)
        in_front = bool(pred[0] < current[0] - self.PUCK_FRONT_CLEARANCE_M)
        receive_ready = (
            incoming
            and in_front
            and self.MIN_LENGTH_M - 0.05 <= pred[0] <= self.HOME_LENGTH_M + 0.12
            and abs(pred[1]) <= width_limit
        )
        strike_ready = (
            self.STRIKE_ZONE_MIN_LENGTH_M <= pred[0] <= self.STRIKE_ZONE_MAX_LENGTH_M
            and in_front
            and abs(pred[1]) <= width_limit
        )
        needs_rescue = stalled or (in_corner and puck_speed < 1.2)

        # --- 1. Toestandsmachine ---------------------------------------
        if self.mode == "HOME":
            if needs_rescue:
                self._enter_escape()
            elif receive_ready:
                self._enter("RECEIVE")
                self._touched = False
            elif corner_threat and own_half and puck_speed < 2.5:
                self._enter_escape()
            elif strike_ready:
                self._enter("STRIKE")
        elif self.mode == "RECEIVE":
            touched = float(np.linalg.norm(current - puck_pos)) <= contact + 0.012
            self._touched = self._touched or touched
            settled = puck_speed < self.SETTLED_MPS or puck_vel[0] < -0.2
            if needs_rescue:
                self._enter_escape()
            elif self._touched and settled:
                self._enter("STRIKE" if strike_ready else "RECOVER")
            elif self._mode_time > self.RECEIVE_MAX_TIME_S:
                self._enter("STRIKE" if strike_ready else "RECOVER")
        elif self.mode == "STRIKE":
            puck_hit_away = puck_vel[0] < -0.35 or puck_pos[0] < self.STRIKE_ZONE_MIN_LENGTH_M
            puck_passed_us = puck_pos[0] > current[0] + 0.02
            reached_end = self._target is not None and current[0] <= self._target[0] + 0.015
            if needs_rescue:
                self._enter_escape()
            elif receive_ready:
                # Puck komt toch op ons af: eerst goed aannemen.
                self._enter("RECEIVE")
                self._touched = False
            elif puck_hit_away or puck_passed_us or reached_end:
                self._enter("RECOVER")
        elif self.mode == "ESCAPE":
            gone = puck_pos[0] < 0.03
            pushed = self._escape_phase == 1 and puck_speed > 1.0
            lost_it = puck_speed > 1.5 and self._mode_time > 0.6
            if gone or pushed or lost_it or self._mode_time > 2.5:
                self._enter("RECOVER")
        elif self.mode == "RECOVER":
            if needs_rescue:
                self._enter_escape()
            elif receive_ready:
                self._enter("RECEIVE")
                self._touched = False
            elif strike_ready:
                self._enter("STRIKE")
            elif current[0] >= self.HOME_LENGTH_M - 0.03:
                self._enter("HOME")

        # --- 2. Snelheid voor de actieve modus --------------------------
        desired = self._velocity(
            current=current,
            pred=pred,
            puck_pos=puck_pos,
            puck_vel=puck_vel,
            width_limit=width_limit,
            back_wall=back_wall,
            half_width=half_width,
            mallet_radius=mallet_radius,
            contact=contact,
            x_lo=x_lo,
            x_hi=x_hi,
        )

        # Bail-out: de mallet zelf in een hoekschijf en niet bezig met een
        # redding of aanname -> direct weg richting het veldmidden.
        if self.mode in ("HOME", "RECOVER", "STRIKE") and self._corner_distance(
            current, back_wall, half_width
        ) < self.CORNER_RADIUS_M:
            away = -current
            norm = float(np.linalg.norm(away))
            if norm > 1e-6:
                desired = away / norm * self.ESCAPE_SPEED_MPS

        ramped = self._ramp_velocity(desired)
        self._prev_velocity = ramped
        return ramped

    # ------------------------------------------------------------------ #
    _STAT_KEYS = {"RECEIVE": "receive", "STRIKE": "strike", "ESCAPE": "escape"}

    def _enter(self, mode: str) -> None:
        if mode != self.mode:
            self.mode = mode
            self._mode_time = 0.0
            key = self._STAT_KEYS.get(mode)
            if key is not None:
                self.stats[key] += 1

    def _enter_escape(self) -> None:
        self._enter("ESCAPE")
        self._escape_phase = 0
        self._target = None

    def _velocity(
        self,
        current: np.ndarray,
        pred: np.ndarray,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        width_limit: float,
        back_wall: float,
        half_width: float,
        mallet_radius: float,
        contact: float,
        x_lo: float,
        x_hi: float,
    ) -> np.ndarray:
        if self.mode == "STRIKE":
            return self._strike_velocity(current, pred, puck_vel, width_limit, back_wall, half_width, mallet_radius, x_lo, x_hi)

        if self.mode == "RECEIVE":
            # Voor de puck gaan staan en meebewegen: contact met lage snelheid.
            speed = float(np.linalg.norm(puck_vel))
            if speed > 1e-3:
                direction = puck_vel / speed
            else:
                direction = np.array([1.0, 0.0], dtype=np.float64)
            direction[0] = max(direction[0], 0.35)
            direction /= max(float(np.linalg.norm(direction)), 1e-6)
            target = pred + direction * (contact + self.CUSHION_EXTRA_M)
            # Staan we al vóór de puck? Blijf op post en ga met hem mee.
            if current[0] >= puck_pos[0] + contact * 0.5 and target[0] < current[0]:
                target = current.copy()
            target = self._clamp_workspace(target, x_lo, x_hi, width_limit, back_wall, half_width, mallet_radius, True)
            desired = (target - current) * self.RECEIVE_GAIN + puck_vel * self.RECEIVE_MATCH
            return self._cap(desired, self.RECEIVE_SPEED_MPS)

        if self.mode == "ESCAPE":
            # Fase 0: achter de puck komen (dieper dan de puck, zelfde breedte).
            # Fase 1: erdoorheen duwen richting de middenlijn.
            if self._escape_phase == 0:
                target = pred + np.array([contact, 0.0], dtype=np.float64)
                if float(np.linalg.norm(current - puck_pos)) <= contact + 0.025 or self._mode_time > 0.6:
                    self._escape_phase = 1
            if self._escape_phase == 1:
                target = pred + np.array([contact - self.ESCAPE_PUSH_M, 0.0], dtype=np.float64)
            target = self._clamp_workspace(target, x_lo, x_hi, width_limit, back_wall, half_width, mallet_radius, True)
            self._target = target
            desired = (target - current) * 6.0
            return self._cap(desired, self.ESCAPE_SPEED_MPS)

        # HOME / RECOVER: rustig terug naar de wachtpositie achterin.
        idle_width = float(np.clip(puck_pos[1] * self.HOME_TRACK_GAIN, -width_limit * 0.6, width_limit * 0.6))
        home = np.array([self.HOME_LENGTH_M, idle_width], dtype=np.float64)
        desired = (home - current) * 4.5
        return self._cap(desired, self.HOME_SPEED_MPS)

    def _strike_velocity(
        self,
        current: np.ndarray,
        pred: np.ndarray,
        puck_vel: np.ndarray,
        width_limit: float,
        back_wall: float,
        half_width: float,
        mallet_radius: float,
        x_lo: float,
        x_hi: float,
    ) -> np.ndarray:
        target = self._strike_target(pred, width_limit, back_wall, half_width, mallet_radius, x_lo, x_hi)
        self._target = target
        width_error = float(target[1] - current[1])

        if self.STRIKE_STYLE != "CHARGE_AND_SNAP":
            # DIRECT_THROUGH: één vloeiende vector met constante slagsnelheid.
            delta = target - current
            dist = float(np.linalg.norm(delta))
            if dist < 1e-6:
                return np.zeros(2, dtype=np.float64)
            direction = delta / dist
            return np.asarray(
                [direction[0] * self.STRIKE_FORWARD_SPEED_MPS, direction[1] * self.STRIKE_SIDE_SPEED_MPS],
                dtype=np.float64,
            )

        windup_x = float(np.clip(pred[0] + self.WINDUP_M, self.MIN_LENGTH_M, min(self.MAX_LENGTH_M, x_hi)))
        can_windup = bool(puck_vel[0] < self.INCOMING_MPS and pred[0] < current[0])
        aligning = abs(width_error) > self.SNAP_WIDTH_TOLERANCE_M
        winding = can_windup and current[0] < windup_x - 0.02

        if aligning or winding:
            # Fase A: breedte uitzetten en op afstand blijven voor de aanloop.
            if can_windup:
                v_len = float(np.clip((windup_x - current[0]) * 4.0, -self.HOME_SPEED_MPS, self.HOME_SPEED_MPS))
            else:
                v_len = 0.0
            v_wid = float(np.clip(width_error * 9.0, -self.ALIGN_SPEED_MPS, self.ALIGN_SPEED_MPS))
            return np.asarray([v_len, v_wid], dtype=np.float64)

        # Fase B: uitgelijnd -> vol gas recht naar voren door de puck heen.
        v_len = -self.STRIKE_FORWARD_SPEED_MPS
        v_wid = float(np.clip(width_error * 6.0, -0.35, 0.35))
        return np.asarray([v_len, v_wid], dtype=np.float64)

    # ------------------------------------------------------------------ #
    def _strike_target(
        self,
        puck: np.ndarray,
        width_limit: float,
        back_wall: float,
        half_width: float,
        mallet_radius: float,
        x_lo: float,
        x_hi: float,
    ) -> np.ndarray:
        """Eindpunt van de follow-through, nooit in een hoekschijf."""
        target_length = float(np.clip(puck[0] - self.FOLLOW_THROUGH_M, self.MIN_LENGTH_M, self.MAX_LENGTH_M))
        contact = mallet_radius + self.PUCK_RADIUS_M

        if not self.AIM_AT_GOAL:
            target_width = float(np.clip(puck[1], -width_limit, width_limit))
        else:
            goal = np.asarray([-min(self.GOAL_X_ABS_M, back_wall + 0.25), 0.0], dtype=np.float64)
            shot_dir = goal - puck
            norm = float(np.linalg.norm(shot_dir))
            if norm > 1e-6:
                shot_dir /= norm
                contact_center = puck - shot_dir * contact
                # Alleen richten als we niet tegen de achterwand aan schieten.
                denom = min(shot_dir[0], -1e-6)
                slope = shot_dir[1] / denom
                target_width = contact_center[1] + slope * (target_length - contact_center[0])
            else:
                target_width = float(puck[1])
            target_width = float(np.clip(target_width, -width_limit, width_limit))

        target = np.asarray([target_length, target_width], dtype=np.float64)
        return self._clamp_workspace(target, x_lo, x_hi, width_limit, back_wall, half_width, mallet_radius, False)

    def _clamp_workspace(
        self,
        point: np.ndarray,
        x_lo: float,
        x_hi: float,
        width_limit: float,
        back_wall: float,
        half_width: float,
        mallet_radius: float,
        allow_corner: bool,
    ) -> np.ndarray:
        """Houdt targets bereikbaar en - behalve bij de redding - uit de hoeken."""
        x = float(np.clip(point[0], min(self.MIN_LENGTH_M - 0.2, x_lo), max(self.MAX_LENGTH_M + 0.2, x_hi)))
        y = float(np.clip(point[1], -width_limit, width_limit))
        # Alleen de diepste grens van de fysieke werkruimte is hard.
        x = float(np.clip(x, x_lo, x_hi))

        if allow_corner:
            return np.asarray([x, y], dtype=np.float64)

        # Projecteer uit de hoekschijven van onze eigen achterwand.
        for sign in (1.0, -1.0):
            corner = np.asarray([back_wall, sign * half_width], dtype=np.float64)
            delta = np.asarray([x, y], dtype=np.float64) - corner
            if float(np.linalg.norm(delta)) < self.CORNER_RADIUS_M:
                away = -corner
                norm = float(np.linalg.norm(away))
                if norm > 1e-6:
                    away /= norm
                x, y = corner + away * self.CORNER_RADIUS_M
                y = float(np.clip(y, -width_limit, width_limit))
                x = float(np.clip(x, x_lo, x_hi))
        return np.asarray([x, y], dtype=np.float64)

    @staticmethod
    def _corner_distance(point: np.ndarray, back_wall: float, half_width: float) -> float:
        """Afstand vanaf de dichtstbijzijnde tafelhoek (fillet-middelpunt niet nodig)."""
        dx = back_wall - abs(float(point[0]))
        dy = half_width - abs(float(point[1]))
        return float(np.hypot(max(dx, 0.0), max(dy, 0.0)))

    @staticmethod
    def _cap(velocity: np.ndarray, speed: float) -> np.ndarray:
        norm = float(np.linalg.norm(velocity))
        if norm > speed > 0.0:
            return velocity * (speed / norm)
        return velocity

    def _ramp_velocity(self, desired_velocity: np.ndarray) -> np.ndarray:
        """Vloeiende acceleratieramp zonder plotselinge snelheidssprongen."""
        max_delta = self.MAX_ACCEL_MPS2 * self.CONTROL_DT_S
        delta = desired_velocity - self._prev_velocity
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm > max_delta > 0.0:
            delta = delta * (max_delta / delta_norm)
        velocity = self._prev_velocity + delta
        vx = float(np.clip(velocity[0], -self.STRIKE_FORWARD_SPEED_MPS, self.HOME_SPEED_MPS))
        vy = float(np.clip(velocity[1], -self.STRIKE_SIDE_SPEED_MPS, self.STRIKE_SIDE_SPEED_MPS))
        return np.asarray([vx, vy], dtype=np.float64)


# Backwards-compatible name used by existing callers and saved configurations.
StrikerDefenderOpponent = CornerAwareStrikerOpponent
