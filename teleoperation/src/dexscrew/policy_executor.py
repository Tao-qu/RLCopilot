from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .schema import extract_hand_positions_xhand, hand_positions_to_action

OBS_DIM = 96
PROPRIO_HIST_LEN = 30
PROPRIO_DIM = 24
ACTION_SCALE = 0.04167

XHAND_TO_POLICY_IDX = np.asarray([3, 4, 5, 6, 7, 10, 11, 8, 9, 0, 1, 2], dtype=np.int64)
POLICY_TO_XHAND_IDX = np.argsort(XHAND_TO_POLICY_IDX)

POLICY_DOF_LOWER_LIMITS = np.asarray(
    [-0.1750, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.6000, -1.0500, -0.1700],
    dtype=np.float32,
)
POLICY_DOF_UPPER_LIMITS = np.asarray(
    [0.1750, 1.9200, 1.9200, 1.9200, 1.9200, 1.9200, 1.9200, 1.9200, 1.9200, 1.7300, 1.5700, 1.8300],
    dtype=np.float32,
)


@dataclass(frozen=True)
class DexScrewPolicyPreset:
    checkpoint_name: str
    initial_target_policy: tuple[float, ...]
    zero_action_slice: tuple[int, int]


POLICY_PRESETS = {
    "screwdriver": DexScrewPolicyPreset(
        checkpoint_name="screwdriver.pt",
        initial_target_policy=(-0.17, 1.2, 0.4, 1.2, 0.4, 0.0, 0.0, 0.0, 0.0, 1.15, 0.6, 0.1),
        zero_action_slice=(5, 7),
    ),
    "nut_bolt": DexScrewPolicyPreset(
        checkpoint_name="nut_bolt.pt",
        initial_target_policy=(-0.17, 1.1, 0.4, 1.1, 0.4, 0.0, 0.0, 0.0, 0.0, 1.3, 0.6, 0.45),
        zero_action_slice=(5, 9),
    ),
}


def available_policy_names() -> list[str]:
    return sorted(POLICY_PRESETS)


def convert_xhand_to_policy_order(values: np.ndarray | list[float]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    return values[XHAND_TO_POLICY_IDX]


def convert_policy_to_xhand_order(values: np.ndarray | list[float]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    return values[POLICY_TO_XHAND_IDX]


class DexScrewHandPolicyExecutor:
    def __init__(
        self,
        *,
        policy_name: str = "screwdriver",
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        query_every_steps: int = 1,
        action_scale: float = ACTION_SCALE,
    ) -> None:
        if policy_name not in POLICY_PRESETS:
            raise ValueError(f"Unknown dexscrew policy preset '{policy_name}'. Choices: {available_policy_names()}")

        preset = POLICY_PRESETS[policy_name]
        default_checkpoint = Path(__file__).resolve().parent / "checkpoints" / preset.checkpoint_name
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else default_checkpoint
        self.policy_name = policy_name
        self.device = device
        self.query_every_steps = max(1, int(query_every_steps))
        self.action_scale = float(action_scale)
        self.initial_target_policy = np.asarray(preset.initial_target_policy, dtype=np.float32)
        self.zero_action_slice = preset.zero_action_slice

        self._torch = None
        self._model = None
        self._obs_mean = None
        self._obs_var = None
        self._sa_mean = None
        self._sa_var = None
        self._point_cloud_info = None

        self.enabled = False
        self._step_count = 0
        self._obs_vector = None
        self._proprio_hist_buffer = None
        self._cached_target_policy = None
        self._prev_target_policy = self.initial_target_policy.copy()

    def _require_torch(self):
        if self._torch is None:
            try:
                import torch
            except ImportError as exc:
                raise ImportError(
                    "DexScrewHandPolicyExecutor requires torch. Activate an environment with torch installed."
                ) from exc
            self._torch = torch
        return self._torch

    def _load_policy(self) -> None:
        if self._model is not None:
            return

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"DexScrew checkpoint not found: {self.checkpoint_path}")

        torch = self._require_torch()
        self._model = torch.jit.load(str(self.checkpoint_path), map_location=self.device)
        self._model.eval()

        self._obs_mean = self._model.running_mean.unsqueeze(0).to(self.device).float()
        self._obs_var = self._model.running_var.unsqueeze(0).to(self.device).float()
        self._sa_mean = self._model.sa_mean.unsqueeze(0).to(self.device).float()
        self._sa_var = self._model.sa_var.unsqueeze(0).to(self.device).float()
        self._point_cloud_info = torch.zeros((1, 100, 3), device=self.device, dtype=torch.float32)

    def reset(self, current_hand_positions_xhand: np.ndarray | list[float] | None = None) -> None:
        self._load_policy()
        torch = self._require_torch()

        if current_hand_positions_xhand is None:
            current_policy = self.initial_target_policy.copy()
            target_policy = self.initial_target_policy.copy()
        else:
            current_policy = convert_xhand_to_policy_order(current_hand_positions_xhand)
            target_policy = current_policy.copy()

        base = torch.as_tensor(
            np.concatenate([current_policy, target_policy], axis=0),
            device=self.device,
            dtype=torch.float32,
        )
        self._proprio_hist_buffer = base.view(1, 1, PROPRIO_DIM).repeat(1, PROPRIO_HIST_LEN, 1)
        self._obs_vector = torch.zeros((1, OBS_DIM), device=self.device, dtype=torch.float32)
        self._prev_target_policy = target_policy.copy()
        self._cached_target_policy = target_policy.copy()
        self._step_count = 0

    def set_enabled(self, enabled: bool, current_hand_positions_xhand: np.ndarray | list[float] | None = None) -> None:
        if enabled and not self.enabled:
            self.reset(current_hand_positions_xhand)
        self.enabled = enabled

    def _update_proprio_hist(self, current_policy: np.ndarray, target_policy: np.ndarray) -> None:
        torch = self._require_torch()
        current_dof = torch.as_tensor(current_policy, device=self.device, dtype=torch.float32)
        target_dof = torch.as_tensor(target_policy, device=self.device, dtype=torch.float32)
        current_proprio = torch.cat([current_dof, target_dof], dim=0).view(1, 1, PROPRIO_DIM)
        self._proprio_hist_buffer = torch.cat([self._proprio_hist_buffer[:, 1:], current_proprio], dim=1)

    def _query_target_policy(self, current_hand_positions_xhand: np.ndarray) -> np.ndarray:
        torch = self._require_torch()
        self._load_policy()

        current_policy = convert_xhand_to_policy_order(current_hand_positions_xhand)

        with torch.no_grad():
            obs = torch.clamp(self._obs_vector.float(), -5.0, 5.0)
            obs = torch.nn.functional.pad(obs, (0, OBS_DIM - obs.shape[1]))
            norm_obs = (obs - self._obs_mean) / torch.sqrt(self._obs_var + 1e-5)
            norm_obs = torch.clamp(norm_obs, -5.0, 5.0)

            norm_hist = (self._proprio_hist_buffer.float() - self._sa_mean) / torch.sqrt(self._sa_var + 1e-5)
            norm_hist = torch.clamp(norm_hist, -5.0, 5.0)

            action_delta, *_ = self._model(
                {
                    "obs": norm_obs,
                    "proprio_hist": norm_hist,
                    "point_cloud_info": self._point_cloud_info,
                }
            )
            action_delta = torch.clamp(action_delta, -1.0, 1.0).squeeze(0).cpu().numpy().astype(np.float32)

        start, stop = self.zero_action_slice
        action_delta[start:stop] = 0.0

        target_policy = np.clip(
            action_delta * self.action_scale + self._prev_target_policy,
            POLICY_DOF_LOWER_LIMITS,
            POLICY_DOF_UPPER_LIMITS,
        ).astype(np.float32)

        self._prev_target_policy = target_policy.copy()
        self._obs_vector = self._proprio_hist_buffer[:, -3:, :].reshape(1, -1).clone()
        self._update_proprio_hist(current_policy, target_policy)
        return target_policy

    def step(self, hand_observation: dict[str, Any] | np.ndarray | list[float]) -> np.ndarray:
        if isinstance(hand_observation, dict):
            current_hand_positions_xhand = extract_hand_positions_xhand(hand_observation)
        else:
            current_hand_positions_xhand = np.asarray(hand_observation, dtype=np.float32)

        if not self.enabled:
            self.set_enabled(True, current_hand_positions_xhand)

        if self._cached_target_policy is None or self._step_count % self.query_every_steps == 0:
            self._cached_target_policy = self._query_target_policy(current_hand_positions_xhand)

        self._step_count += 1
        return convert_policy_to_xhand_order(self._cached_target_policy)

    def step_as_action_dict(
        self,
        hand_observation: dict[str, Any] | np.ndarray | list[float],
        *,
        action_prefix: str = "hand_",
    ) -> dict[str, float]:
        return hand_positions_to_action(self.step(hand_observation), action_prefix=action_prefix)
