from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

TRIGGER_KEY = "policy_trigger"

ARM_ACTION_KEYS = [f"arm_joint_{i}.pos" for i in range(7)]
HAND_ACTION_KEYS = [f"hand_joint_{i}.pos" for i in range(12)]
ACTION_KEYS_WITH_TRIGGER = [*ARM_ACTION_KEYS, *HAND_ACTION_KEYS, TRIGGER_KEY]

ARM_POSITION_KEYS = [f"arm_joint_{i}.pos" for i in range(7)]
ARM_VELOCITY_KEYS = [f"arm_joint_{i}.vel" for i in range(7)]
ARM_EE_POSE_KEYS = [f"arm_ee_pose.{i:02d}" for i in range(16)]
HAND_POSITION_KEYS = [f"hand_joint_{i}.pos" for i in range(12)]
HAND_TORQUE_KEYS = [f"hand_joint_{i}.torque" for i in range(12)]
OBSERVATION_STATE_KEYS = [
    *ARM_POSITION_KEYS,
    *ARM_VELOCITY_KEYS,
    *ARM_EE_POSE_KEYS,
    *HAND_POSITION_KEYS,
    *HAND_TORQUE_KEYS,
]

HAND_OBSERVATION_KEYS = [f"joint_{i}.pos" for i in range(12)]

EXPECTED_STATE_DIM = len(OBSERVATION_STATE_KEYS)
EXPECTED_ACTION_DIM_WITH_TRIGGER = len(ACTION_KEYS_WITH_TRIGGER)


def build_observation_state_vector(
    observation: Mapping[str, Any],
    ordered_keys: list[str] | None = None,
) -> np.ndarray:
    ordered_keys = OBSERVATION_STATE_KEYS if ordered_keys is None else ordered_keys
    return np.asarray([float(observation[key]) for key in ordered_keys], dtype=np.float32)


def extract_hand_positions_xhand(hand_observation: Mapping[str, Any]) -> np.ndarray:
    if HAND_POSITION_KEYS[0] in hand_observation:
        keys = HAND_POSITION_KEYS
    else:
        keys = HAND_OBSERVATION_KEYS
    return np.asarray([float(hand_observation[key]) for key in keys], dtype=np.float32)


def hand_positions_to_action(
    hand_positions_xhand: np.ndarray | list[float],
    *,
    action_prefix: str = "hand_",
) -> dict[str, float]:
    hand_positions_xhand = np.asarray(hand_positions_xhand, dtype=np.float32).reshape(-1)
    if hand_positions_xhand.shape[0] != 12:
        raise ValueError(f"Expected 12 hand joint positions, got {hand_positions_xhand.shape[0]}")
    return {
        f"{action_prefix}joint_{index}.pos": float(hand_positions_xhand[index])
        for index in range(hand_positions_xhand.shape[0])
    }


def split_robot_action(action: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    arm_action = {key: float(value) for key, value in action.items() if key.startswith("arm_")}
    hand_action = {key: float(value) for key, value in action.items() if key.startswith("hand_")}
    return arm_action, hand_action


def strip_trigger(action: Mapping[str, Any], *, trigger_key: str = TRIGGER_KEY) -> dict[str, Any]:
    return {key: value for key, value in action.items() if key != trigger_key}
