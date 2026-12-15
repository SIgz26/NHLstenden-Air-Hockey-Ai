# Orion Vision — Projectcontext

> NASLAGWERK voor AI-assistenten en ontwikkelaars. Dit bestand beschrijft hoe het systeem werkt,
> zodat niet elk bestand herlezen hoeft te worden. Laatst bijgewerkt: 15 december 2026.
> Verifieer feiten hier tegen de code voordat je grote wijzigingen doet; dit bestand kan verouderen.

## 1. Wat is dit project?

Een **air hockey-tafel met een HW-bot mallet (robot)** die tegen een mens of een AI speelt.
Drie kernonderdelen:

1. **Vision** — camera(boven de tafel) detecteert mallets en puck (OpenCV, diverse engines).
2. **PLC-regeling** — een Phoenix Contact PLC (AXC F 3152) stuurt de HW-bot aan via **OPC UA**
   (target velocity in mm/s), met harde veiligheidslimits.
3. **RL/AI** — Gymnasium-omgevingen + Stable-Baselines3 (SAC en PPO) trainen policy's;
   SAC-inference draait live op 100 Hz tegen de echte tafel.

Python ≥ 3.13. Dependencies (pyproject.toml): `asyncua`, `gymnasium`, `numpy`, `opencv-contrib-python`,
`pandas`, `pyqt5`, `stable-baselines3`, `tensorboard`, `torch`, `vmbpy` (GigE-camera), `matplotlib`, `seaborn`, `psutil`.

## 2. Mappenstructuur

| Map | Inhoud |
|---|---|
| `ai/` | Gym-env's, trainingsworkers, SAC-inference, scripted opponents |
| `ai/opponents/` | Rule-based tegenstanders (incl. `modular/` FSM-subpackage) |
| `core/` | Fysica-contract, camera-workers, PLC/OPC UA, SimBridge, match simulator |
| `core/engines/` | Wisselbare puck-/mallet-detectie-controllers |
| `ui/` | PyQt5 dashboards (trainer, live, playground, digital twin) |
| `tools/` | Diagnose-scripts (homing, GigE, generiek) |
| `models/` | Getrainde `.zip`-checkpoints + run-mappen + `.control.json`-profielen |
| `tests/` | pytest-suite (env, rewards, physics, workers, sim bridge, NUC-guard) |
| `research/` | `analytics.py` — run-analyse en model-benchmarking |
| `intro/` | Intro-widget in de app |
| `main.py` | App-startpunt (`OrionMainWindow`), BETA 1.2.2 |
| `benchmark_headless.py`, `standalone_viewer.py` | Headless benchmark / losse viewer |

## 3. Coördinaten & physicallye contract (`core/coordinate_contract.py`)

**Belangrijkste convention — lees dit eerst:**

- Interne fysica (env, SimBridge) gebruikt **[length, width]** = [Y-tafellengte, X-tafelbreedte].
- Policy-observaties en -actions gebruiken **fysische [X, Y]**-orde:
  **X = tafelbreedte (PLC X, zijwaarts)**, **Y = tafellengte (PLC Y, richting doelen)**.
  De swap gebeurt in `physical_xy_state_to_observation()` (index-permutatie `[1,0,3,2,...]`).
- Goals zitten op de **lengte-as** (intern `pos[0]`); puck-banen richting doel zijn dus Y-banen.
- Alles in **SI-eenheden (m, m/s)** in de env; PLC communiceert in **mm/s**.

Constanten:

| Naam | Waarde |
|---|---|
| Tafel | 1.94 m × 1.02 m, goal-breedte 0.25 m |
| Mallet | ⌀ 95 mm; puck ⌀ 73 mm; collision-afstand = som van radii |
| Puck max speed | 5.0 m/s |
| Mallet speeds | forward 1.8, reverse 1.5, lateral 1.5 m/s; motor max 2.4 m/s |
| Control dt | 0.01 s |
| PLC-bounds (physical) | X ∈ (-462.5, 462.5) mm, Y ∈ (-20, 810) mm |
| PLC-bounds (safe) | X ∈ (-442.5, 442.5), Y ∈ (0, 790) mm |
| NUC-bounds | X ∈ (-440.5, 440.5), Y ∈ (2, 788) mm |

Functies: `apply_nuc_edge_guard()` (NUC-remcurve bij randen, latency 0.04 s, KP 8.0),
`physical_state_to_observation()` / `physical_xy_state_to_observation()`,
`action_to_velocity_mps()` / `xy_action_to_velocity_mps()`, `limit_plc_velocity_mps()`,
`action_to_plc_velocity_mm_s()`.

### 12D-observatie (genormaliseerd, clipped op [-1,1])

Orde in `physical_xy_state_to_observation` (fysisch X/Y):
puck-pos (2), puck-vel (2, /5.0), opponent-pos (2), robot-pos (2),
puck-robot relatieve pos (2, /veldimensie), puck-robot relatieve vel (2, /7.4).
Posities genormaliseerd op halve veldafmetingen; relatieve waarden op volledige dimensie.

## 4. De trainingsomgeving (`ai/air_hockey_env.py`)

`AirHockeyGymEnv(gym.Env)` — 632 regels, star rigid-body-simulatie.

- **Obs space**: Box(-1,1, shape=(12,), float32). **Act space**: Box(-1,1, shape=(2,)) = genormaliseerde target velocity.
- **Constructor-args**: `max_episode_steps=1000`, `seed`, `reward_mode` (aggressive/balanced/defensive),
  `opponent_type` (none/static/complex), `puck_start_side` (robot/opponent), `opponent_speed_scale` (0..1, sim-only).
- **Fysica**: puck 0.020 kg, mallet 0.110 kg, restitution 0.85, wall damping 0.90,
  puck air friction 0.005, H-bot accel/speed-limits via `_advance_mallet()`.
- **Step-pijplijn**: action → target velocity → `_advance_mallet` → puck-integratie →
  `_resolve_puck_walls` → `_resolve_mallet_puck_collision` → `_compute_step_reward` → obs via `_make_observation`.

### Reward-profielen

| Profiel | goal_for | goal_against | robot_contact | clear_bonus | wall_penalty | opp_contact |
|---|---|---|---|---|---|---|
| aggressive | +60 | -40 | 0.6 | 0.8 | 0.05 | 0.05 |
| balanced | +50 | -50 | 0.45 | 1.0 | 0.05 | 0.10 |
| defensive | +45 | -65 | 0.35 | 1.2 | 0.06 | 0.15 |

Base = -0.02 per stap in alle profielen.

### Reward-componenten (`_compute_step_reward`, regels ~376-515)

- `base` (-0.02), `clear_bonus` (puck van eigen helft af bij recente contact + vel>0.3)
- `defensive_alignment` (puck op eigen helft → beloon Y-uitlijning met puck)
- `wall_proximity` + `wall_push` (zijwanden, voorste lijn, achterwand/eigen doel; ×2.5 profiel-waarde)
- `robot_contact` (+forward_impulse bij impact; `own_goal_hit_penalty` -0.25×impulse bij terugwaartse tik)
- `forward_wait_penalty` / `home_positioning` (positionering t.o.v. puck op helft tegenstander)
- `action_regularization` (-0.005 × Σaction²)
- **`corner_stall_penalty` = -0.02 HARDCODED** (regel ~502): bij stilstand near back/side wall
  met niet-verbeterende puck-afstand. ⚠️ Niet instelbaar via profiel — openstaande taak om dit
  aanpasbaar te maken (constructor-parameter).
- `opponent_contact_penalty`, `goal` (+goal_for / -goal_against)

## 5. Skill-envs (subklassen van AirHockeyGymEnv)

- `ai/puck_x_alignment_env.py`: `PuckXAlignmentEnv` (laterale X-uitlijning met puck) +
  `MovingPuckXAlignmentEnv` (bewegende puck). Eigen rewards: `x_alignment` (-4×error),
  `alignment_progress` (+1.5×progress). Max x-snelheid 0.2 m/s.
- `ai/sac_skill_envs.py`: vier progressieve 12D-envs voor fysieke transfer:
  `ApproachPuckEnv` → `ContactTaskEnv` → `GentleContactEnv` → `DirectedHitEnv`.
- (Vroeger bestonden `ai/defense_env.py` + `tools/training02.py` — 2-stage defense pipeline —
  maar die zijn **verwijderd**; alleen `models/puck_x_alignment_sac.zip` en run-mappen resteert.)

## 6. Trainingsworkers (QT-thread workers)

| Bestand | Doel |
|---|---|
| `ai/trainer_worker.py` | `SACTrainerWorker` (vol match, eval elke 50k steps, metrics-callback) + `PPOCurriculumWorker` |
| `ai/sac_single_env_trainer.py` | Herbruikbare trainer voor standalone envs; `SACPuckXAlignmentTrainerWorker` subclass |
| `ai/sac_skill_trainer.py` | Sequentiële skill-trainer; bewaart beste checkpoint per skill |
| `ai/train_curriculum.py` | **3-stage PPO-curriculum** met early stopping (`make_env`, `train_stage`, `main`) |
| `ai/puck_hit_trainer.py` | Standalone SAC voor harde goal-gerichte puck-hits |
| `ai/generate_dummy_model.py` | Untrained SAC-archive voor smoke tests |

LR-schedule patroon: `linear_schedule(initial, final=1e-5)` in `trainer_worker.py`.
Let op bij resume: SB3 lr resetten handmatig via scheduler-instelling (historisch resume-probleem).

## 7. Live-inference & regeling

- `ai/sac_controller.py`: `LiveSACController` — laadt SB3-model (SAC of PPO), bouwt obs uit
  SimBridge, `predict_action()` → (float, float). `preload_sac_runtime()` / `check_sac_runtime()`.
- `ai/agent_worker.py`: `SACAgentWorker` (QThread) — 100 Hz inference; converteert naar PLC-snelheden
  met verschillende **action-profielen**: basis, `puck_x_alignment`, `puck_x_alignment_500`,
  `staged_sac`, `staged_sac_500`.
- `ai/scripted_worker.py`: `ScriptedOpponentWorker` — rule-based tegenstander live.
- `core/sim_bridge.py` (42 KB, kern-bestand): `SimBridge` — vertaalt telemetry naar 12D-obs;
  table-bounds, trim-offsets, kalibratie-hoeken, perspective-matrix, puck-traject-predictie,
  robot/puck-posities in mm, velocity-filtering, `predict_puck_trajectory()`.
- `core/opcua_worker.py`: `OpcUaWorker` — non-blocking OPC UA naar CODESYS PLC
  (nodes `GVL_Machine.*`: pose.rX/rY, nState, rTargetVx/Vy); schrijft op 100 Hz;
  schrijf-blok States {0,10,20,25,60,90}; velocity-limiting naar mm/s.
- `core/match_simulator.py`: `MatchSimulator` — modes human_vs_ai / ai_vs_ai / ai_vs_scripted;
  obs/action-mirroring voor rechter-speler; muis-besturing; goal-reset.
- `core/plc_bridge.py`: PLC-verbinding (Phoenix Contact AXC F 3152).

## 8. Vision-pijplijn

- `core/live_worker.py`: `LiveCameraWorker` — webcam (QThread), Kalman-filter, engine-swap,
  fisheye-correctie, recording, table-overlay.
- `core/gige_worker.py`: `GigECameraWorker` — identieke API mbv `vmbpy` (GigE-camera).
- `core/engines/`: `hsv_engine`, `hybrid_engine`, `circle_contour_engine`, `hough_circle_engine`,
  `bg_subtraction_engine`, `aruco_tracker` (ArUco-markers op mallets), `base_engine`.
- `core/auto_calibration.py`: automatische hoek-detectie (cirkel-refinement) + `ManualTableCalibrator`.
- `core/table_overlay.py`: OpenCV-tekenhelpers. `core/vision_engine.py`: video-bestandspeler.

## 9. Tegenstanders (`ai/opponents/`)

Alle subclassen `BaseOpponent.get_action(puck_pos, puck_vel, opponent_pos, field_length, field_width, mallet_radius)`.

| Class | Bestand | Gedrag |
|---|---|---|
| `BasicHit` | basic.py | Eenvoudige hit |
| `DefenderOpponent` | defender.py | Doelverdediging |
| `AttackerOpponent`, `ComplexOpponent` | attacker.py | Aanval; Complex voorspelt intercept (default in env) |
| `SimpleStrikerOpponent` (alias `StrikerDefenderOpponent`) | striker_defender.py | Instelbare slag-vormen voor HW-bot test |
| `CornerAwareStrikerOpponent` (alias `StrikerDefenderOpponent`) | corner.py | Aanname, hoek ontwijken, hard slaan |
| Experimentele FSM | experimentel.py | Ontvang zacht, sla hard uit hoeken |
| `ModularOpponent` | modular/controller.py | FSM: states defend/receive/strike/corner_clear + `velocity_controller`, `profiles` (isolated tuning), `config` (gemeten drive-feiten) |

## 10. UI (`ui/`, PyQt5)

`main_window.py` (OrionMainWindow, startpunt via `main.py`), `main_menu.py`,
`ai_trainer_dashboard.py` (SAC-training UI), `live_dashboard.py` (99 KB, grootste: live camera + tuning),
`playground_dashboard.py` (mens-vs-policy matches), `dashboard.py`, `settings_dashboard.py`,
`debug_window.py`, `sound_manager.py`, `widgets/digital_twin_widget.py` (QPainter 2D-tafel).

## 11. Models & run-artefacten (`models/`)

- Losse checkpoints: `puck_x_alignment_sac.zip`, `puck_x_alignment_sac02.zip`, `square_route_sac.zip`,
  `staged_sac_skills_stage1_alignment.zip` … `stage4_directed_hit.zip`.
- Run-mappen: `sac_runs`, `sac_skill_runs`, `puck_hit_runs`, `puck_x_alignment_runs`,
  `square_route_runs`, `resume_match_runs`, `best_match_runs`, `Souping`, `OldModels`, `BaseLineModel`,
  `soup_pipeline_smoke/` (lege stage-mappen, geen modellen).
- **`.control.json`-profielen** (naast .zip): `action_profile` bepaalt hoe `agent_worker` de acties
  converteert — `"puck_x_alignment"` (max 0.2 m/s as-snelheid) of `"staged_hockey_200mm_s"`.
  Nieuwe modellen voor live gebruik moeten een passend control.json krijgen.
- Tensorboard-logs: `sac_air_hockey_tensorboard/`; training-logs: `training_logs/`.

## 12. Tests (`tests/`, pytest)

Dekking o.a.: reward-functies, match simulator, sac controller, scripted worker, trainer dashboard,
sim bridge, OPC UA worker, NUC edge guard, fysieke dimensies, modular opponent, auto-calibration,
table overlay, aruco tracker, live camera discovery. `conftest.py` in projectroot.

## 13. Research (`research/analytics.py`)

Utilities voor SAC/PPO-run-analyse en model-benchmarking (gebruikt o.a. door evaluatie-scripts).

## 14. Bekende valkuilen & openstaande zaken

1. **Assumption-orde wisselt**: interne fysica [length,width] vs. policy [X,Y]. Verwissel nooit
   blindly; gebruik de contract-functies uit `coordinate_contract.py`.
2. **`corner_stall_penalty` is hardcoded -0.02** (air_hockey_env.py regel ~502). Geplande wijziging:
   constructor-parameter zodat stage-curricula -0.15 kunnen gebruiken.
3. **Soup-curriculum nog niet gebouwd**: gepland `tools/train_soup_curriculum.py`
   (stage0 basis 200k → tak 1A align + 1B hit, LR 1e-4, 300k elk → gewichten-soup met ratios
   0.7/0.3 e.d., eval op grid). Bestaat (nog) niet.
4. **Resume met aangepaste LR**: SB3's lr-scheduler moet handmatig ingesteld worden bij resume
   (patroon in `trainer_worker.py::linear_schedule`).
5. `training02.py` en `defense_env.py` bestaan niet meer — oude chats verwijzen ernaar.
6. Sandbox/uitvoering: PowerShell-omgeving; `grep`/`wc` bestaan niet, gebruik Select-String.
   Pytorch loopt met 1 thread (`torch.set_num_threads(1)` in main.py).

## 15. Uitvoeren

```powershell
python "Orion Vision\main.py"                      # app starten
python -m pytest tests                            # tests
python "Orion Vision\ai\train_curriculum.py"       # PPO 3-stage curriculum (CLI)
python "Orion Vision\benchmark_headless.py"        # headless benchmark
```