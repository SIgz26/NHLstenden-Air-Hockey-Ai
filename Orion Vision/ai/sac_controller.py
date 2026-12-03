"""Stable-Baselines3 SAC inference for live SimBridge observations."""

from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

from core.coordinate_contract import physical_xy_state_to_observation

try:
    np: Any = import_module("numpy")
except Exception as exc:
    np = None
    _NUMPY_IMPORT_ERROR: Exception | None = exc
else:
    _NUMPY_IMPORT_ERROR = None

if TYPE_CHECKING:
    from core.sim_bridge import SimBridge

_torch: Any | None = None
_SAC_CLASS: Any | None = None
_PPO_CLASS: Any | None = None
_TORCH_IMPORT_ERROR: Exception | None = None
_SB3_IMPORT_ERROR: Exception | None = None
_SAC_RUNTIME_CHECKED = False


def preload_sac_runtime(
    torch_module: Any | None = None,
    torch_error: Exception | None = None,
    *,
    torch_import_attempted: bool = False,
    sac_class: Any | None = None,
    sac_import_error: Exception | None = None,
    sac_import_attempted: bool = False,
    ppo_class: Any | None = None,
) -> bool:
    """Initialize Torch/SB3 once, preferably before Qt loads its DLLs.

    ``main.py`` passes its pre-Qt Torch/SB3 imports. Other callers may omit
    arguments to perform a guarded lazy check when SAC is first requested.
    Failures are cached and returned as ``False`` rather than retried later in
    a potentially conflicting Windows DLL state.
    """
    global _torch, _SAC_CLASS, _PPO_CLASS, _TORCH_IMPORT_ERROR, _SB3_IMPORT_ERROR
    global _SAC_RUNTIME_CHECKED

    if _SAC_RUNTIME_CHECKED:
        return _torch is not None and _SAC_CLASS is not None

    _SAC_RUNTIME_CHECKED = True
    if torch_import_attempted:
        _torch = torch_module
        _TORCH_IMPORT_ERROR = torch_error
    else:
        try:
            import torch as loaded_torch
        except Exception as exc:
            _torch = None
            _TORCH_IMPORT_ERROR = exc
        else:
            _torch = loaded_torch

    if _torch is None:
        _SAC_CLASS = None
        _SB3_IMPORT_ERROR = (
            sac_import_error if sac_import_attempted else _TORCH_IMPORT_ERROR
        )
        return False

    if sac_import_attempted:
        _SAC_CLASS = sac_class
        _PPO_CLASS = ppo_class
        _SB3_IMPORT_ERROR = sac_import_error
        return _SAC_CLASS is not None

    try:
        from stable_baselines3 import PPO as loaded_ppo, SAC as loaded_sac
    except Exception as exc:
        _SAC_CLASS = None
        _SB3_IMPORT_ERROR = exc
        return False

    _SAC_CLASS = loaded_sac
    _PPO_CLASS = loaded_ppo
    _SB3_IMPORT_ERROR = None
    return True


def check_sac_runtime() -> None:
    """Raise a recoverable error if Torch or Stable-Baselines3 failed to load."""
    preload_sac_runtime()
    if _torch is None:
        raise RuntimeError(
            f"PyTorch could not initialize; SAC inference is unavailable: {_TORCH_IMPORT_ERROR}"
        ) from _TORCH_IMPORT_ERROR
    if _SAC_CLASS is None:
        raise RuntimeError(
            f"Stable-Baselines3 could not initialize; SAC inference is unavailable: {_SB3_IMPORT_ERROR}"
        ) from _SB3_IMPORT_ERROR


def get_torch_runtime() -> Any:
    """Return the initialized Torch module without reloading its DLLs."""
    check_sac_runtime()
    return _torch


class LiveSACController:
    """Load a trained SAC policy and map the live observation to two actions."""

    def __init__(self, sim_bridge: SimBridge, model: Any | None = None, algorithm: str = "sac") -> None:
        algorithm = algorithm.lower()
        if algorithm not in ("sac", "ppo"):
            raise ValueError("algorithm must be 'sac' or 'ppo'")
        self.sim_bridge = sim_bridge
        self.model = model
        self.algorithm = algorithm
        self.observation_adapter_status = ""
        self.action_profile = "default"

    def load_model(self, model_path: str | Path) -> None:
        """Load a Stable-Baselines3 SAC or PPO model from its ``.zip`` archive."""
        path = Path(model_path)
        if path.suffix.lower() != ".zip":
            raise ValueError("SAC model path must point to a .zip file")
        if not path.is_file():
            raise FileNotFoundError(f"SAC model not found: {path}")

        check_sac_runtime()
        model_class = _SAC_CLASS if self.algorithm == "sac" else _PPO_CLASS
        if model_class is None:
            raise RuntimeError(f"Stable-Baselines3 {self.algorithm.upper()} inference is unavailable")
        try:
            model = model_class.load(
                str(path),
                device="cpu",
                custom_objects={
                    "learning_rate": 3e-4,
                    "lr_schedule": lambda _progress_remaining: 3e-4,
                },
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize/load the {self.algorithm.upper()} archive: {exc}") from exc

        observation_shape = model.observation_space.shape
        if observation_shape not in ((8,), (12,)):
            raise ValueError(
                f"Unsupported {self.algorithm.upper()} observation shape "
                f"{observation_shape}; Live View supports only (8,) and (12,)"
            )
        if model.action_space.shape != (2,):
            raise ValueError(
                f"{self.algorithm.upper()} model expects action shape {model.action_space.shape}; Live View requires (2,)"
            )
        profile_path = path.with_suffix(".control.json")
        action_profile = "default"
        if profile_path.is_file():
            try:
                profile_data = json.loads(profile_path.read_text(encoding="utf-8"))
                action_profile = str(profile_data.get("action_profile", "default"))
            except (OSError, ValueError, AttributeError) as exc:
                raise ValueError(f"Invalid model control profile {profile_path}: {exc}") from exc
        if action_profile not in (
            "default",
            "puck_x_alignment",
            "puck_x_alignment_500mm_s",
            "staged_hockey_200mm_s",
            "staged_hockey_500mm_s",
        ):
            raise ValueError(f"Unsupported model action profile: {action_profile}")
        if action_profile != "default" and (
            self.algorithm != "sac" or observation_shape != (12,)
        ):
            raise ValueError("Task-specific action profiles require a 12D SAC model")

        self.model = model
        self.action_profile = action_profile
        if observation_shape == (12,):
            self.observation_adapter_status = (
                f"12D {self.algorithm.upper()} model; physical X/Y observation adapter active "
                "(PLC X=table width, PLC Y=table length). Use a model trained with this X/Y order."
            )
        else:
            self.observation_adapter_status = (
                f"8D {self.algorithm.upper()} model; native observations"
                if not self.sim_bridge.physical_table_calibrated
                else f"8D {self.algorithm.upper()} model; legacy calibrated-axis mapping"
            )
        if self.action_profile == "puck_x_alignment":
            self.observation_adapter_status += (
                "; puck-X profile active (PLC X capped at 200 mm/s, PLC Y locked to 0)"
            )
        elif self.action_profile == "puck_x_alignment_500mm_s":
            self.observation_adapter_status += (
                "; puck-X profile active (PLC X capped at 500 mm/s, PLC Y locked to 0)"
            )
        elif self.action_profile == "staged_hockey_200mm_s":
            self.observation_adapter_status += (
                "; staged-SAC profile active (PLC X/Y capped at 200 mm/s per axis)"
            )
        elif self.action_profile == "staged_hockey_500mm_s":
            self.observation_adapter_status += (
                "; staged-SAC profile active (PLC X/Y capped at 500 mm/s per axis)"
            )

    def _model_observation(self, observation: Any) -> Any:
        """Map live observations to the model's declared coordinate convention."""
        if np is None:
            raise RuntimeError(
                f"NumPy could not initialize; SAC inference is unavailable: {_NUMPY_IMPORT_ERROR}"
            ) from _NUMPY_IMPORT_ERROR

        vector = np.asarray(observation, dtype=np.float32).reshape(-1)
        if vector.shape != (8,) or not np.isfinite(vector).all():
            raise ValueError("SimBridge must provide a finite 8D observation vector")
        if self.model.observation_space.shape == (8,):
            if self.sim_bridge.physical_table_calibrated:
                return vector[[1, 0, 3, 2, 5, 4, 7, 6]]
            return vector
        if self.model.observation_space.shape != (12,):
            raise ValueError(
                "Unsupported SAC observation shape "
                f"{self.model.observation_space.shape}; Live View supports only (8,) and (12,)"
            )
        if not self.sim_bridge.physical_table_calibrated:
            raise RuntimeError(
                "The 8->12 SAC observation adapter requires calibrated physical table bounds"
            )

        physical_state = self.sim_bridge.get_training_physical_state()
        if physical_state is None:
            raise RuntimeError(
                "The 8->12 adapter needs a puck sample and robot position in "
                "calibrated physical table coordinates"
            )
        return physical_xy_state_to_observation(*physical_state)

    def predict_action(self) -> tuple[float, float]:
        """Return normalized physical ``(X_action, Y_action)`` for live state.

        The model is called deterministically for live control. The returned
        action is intentionally validated instead of silently clipping it;
        the shared coordinate contract maps it to bounded actuator units.
        """
        if self.model is None:
            raise RuntimeError("No SAC model is loaded")
        if np is None:
            raise RuntimeError(
                f"NumPy could not initialize; SAC inference is unavailable: {_NUMPY_IMPORT_ERROR}"
            ) from _NUMPY_IMPORT_ERROR

        observation = self._model_observation(
            self.sim_bridge.get_observation_vector()
        )
        now = time.monotonic()
        if now - getattr(self, "_last_observation_log", 0.0) >= 1.0:
            if self.model.observation_space.shape == (12,):
                names = {
                    0: "puck_X_breedte",
                    1: "puck_Y_lengte",
                    2: "puck_vX",
                    3: "puck_vY",
                    4: "tegenstander_X",
                    5: "tegenstander_Y",
                    6: "robot_X",
                    7: "robot_Y",
                    8: "relatieve_X",
                    9: "relatieve_Y",
                    10: "relatieve_vX",
                    11: "relatieve_vY",
                }
            else:
                names = {
                    0: "puck_lengte_legacy",
                    1: "puck_breedte_legacy",
                    2: "puck_snelheid_lengte_legacy",
                    3: "puck_snelheid_breedte_legacy",
                    4: "tegenstander_lengte_legacy",
                    5: "tegenstander_breedte_legacy",
                    6: "robot_lengte_legacy",
                    7: "robot_breedte_legacy",
                }
            indices_to_log = (0, 1)
            print(
                "Modelinvoer:",
                {
                    names[index]: round(float(observation[index]), 3)
                    for index in indices_to_log
                    if index < len(observation)
                },
            )
            self._last_observation_log = now

        with get_torch_runtime().no_grad():
            prediction = self.model.predict(observation, deterministic=True)
        action = prediction[0] if isinstance(prediction, tuple) else prediction
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_array.shape != (2,) or not np.isfinite(action_array).all():
            raise ValueError("SAC model must return a finite 2D action")
        return float(action_array[0]), float(action_array[1])
