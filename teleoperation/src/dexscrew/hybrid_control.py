from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

from lerobot.teleoperators.teleoperator import Teleoperator

from .policy_executor import DexScrewHandPolicyExecutor
from .schema import TRIGGER_KEY, extract_hand_positions_xhand, strip_trigger

logger = logging.getLogger(__name__)


class DexScrewHybridTeleoperator(Teleoperator):
    name = "dexscrew_hybrid_teleop"
    config_class = object

    def __init__(
        self,
        base_teleop: Any,
        hand_executor: DexScrewHandPolicyExecutor,
        *,
        trigger_key: str = TRIGGER_KEY,
    ) -> None:
        self.base_teleop = base_teleop
        self.hand_executor = hand_executor
        self.trigger_key = trigger_key
        self.id = getattr(base_teleop, "id", self.name)
        self._robot_reference = None
        self._policy_enabled = False

    @property
    def action_features(self) -> dict[str, type]:
        features = dict(self.base_teleop.action_features)
        features[self.trigger_key] = float
        return features

    @property
    def feedback_features(self) -> dict:
        return self.base_teleop.feedback_features

    @property
    def is_connected(self) -> bool:
        return self.base_teleop.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self.base_teleop.is_calibrated

    @property
    def policy_enabled(self) -> bool:
        return self._policy_enabled

    def connect(self, calibrate: bool = True) -> None:
        self.base_teleop.connect(calibrate=calibrate)
        self._policy_enabled = False
        self.hand_executor.set_enabled(False)

    def disconnect(self) -> None:
        self.base_teleop.disconnect()
        self._policy_enabled = False
        self.hand_executor.set_enabled(False)

    def calibrate(self) -> None:
        self.base_teleop.calibrate()

    def configure(self) -> None:
        self.base_teleop.configure()

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        self.base_teleop.send_feedback(feedback)

    def set_robot(self, robot: Any) -> None:
        self._robot_reference = robot
        if hasattr(self.base_teleop, "set_robot"):
            self.base_teleop.set_robot(robot)

    def get_status(self) -> dict[str, Any]:
        status = self.base_teleop.get_status() if hasattr(self.base_teleop, "get_status") else {}
        status["policy_enabled"] = self._policy_enabled
        return status

    def reset_initial_pose(self) -> bool:
        if hasattr(self.base_teleop, "reset_initial_pose"):
            return self.base_teleop.reset_initial_pose()
        return False

    def _get_current_hand_observation(self, observation: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        if observation is not None:
            return observation
        if self._robot_reference is None or not hasattr(self._robot_reference, "hand"):
            raise RuntimeError("Robot reference with a 'hand' attribute is required for DexScrew hand policy mode.")
        return self._robot_reference.hand.get_observation()

    def set_policy_enabled(
        self,
        enabled: bool,
        *,
        observation: Mapping[str, Any] | None = None,
    ) -> bool:
        if enabled == self._policy_enabled:
            return self._policy_enabled

        current_hand_positions = None
        if enabled:
            try:
                current_hand_positions = extract_hand_positions_xhand(self._get_current_hand_observation(observation))
            except Exception as exc:
                logger.warning("Failed to synchronize DexScrew hand executor to current hand pose: %s", exc)

        self.hand_executor.set_enabled(enabled, current_hand_positions)
        self._policy_enabled = enabled
        logger.info("DexScrew hand policy %s", "enabled" if enabled else "disabled")
        return self._policy_enabled

    def toggle_policy(self, observation: Mapping[str, Any] | None = None) -> bool:
        return self.set_policy_enabled(not self._policy_enabled, observation=observation)

    def get_action(self, observation: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not self.is_connected:
            raise RuntimeError("Hybrid teleoperator is not connected")

        action = {}
        arm_action = self.base_teleop.arm_teleop.get_action()
        action.update({f"arm_{key}": value for key, value in arm_action.items()})

        if self._policy_enabled:
            hand_observation = self._get_current_hand_observation(observation)
            hand_action = self.hand_executor.step_as_action_dict(hand_observation, action_prefix="hand_")
        else:
            hand_action = {f"hand_{key}": value for key, value in self.base_teleop.hand_teleop.get_action().items()}
        action.update(hand_action)
        action[self.trigger_key] = 1.0 if self._policy_enabled else 0.0
        return action


class TriggerFilteredRobot:
    def __init__(self, robot: Any, *, trigger_key: str = TRIGGER_KEY) -> None:
        self._robot = robot
        self._trigger_key = trigger_key

    def send_action(self, action: Mapping[str, Any]) -> Any:
        return self._robot.send_action(strip_trigger(action, trigger_key=self._trigger_key))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)


def init_hybrid_keyboard_listener(
    toggle_callback: Callable[[], Any] | None = None,
):
    from lerobot.utils.control_utils import is_headless

    events = {
        "exit_early": False,
        "rerecord_episode": False,
        "stop_recording": False,
    }

    if is_headless():
        logger.warning("Headless environment detected. Keyboard inputs are disabled.")
        return None, events

    from pynput import keyboard

    def on_press(key):
        try:
            if key == keyboard.Key.right:
                print("Right arrow key pressed. Exiting loop...")
                events["exit_early"] = True
            elif key == keyboard.Key.left:
                print("Left arrow key pressed. Exiting loop and rerecord the last episode...")
                events["rerecord_episode"] = True
                events["exit_early"] = True
            elif key == keyboard.Key.esc:
                print("Escape key pressed. Stopping...")
                events["stop_recording"] = True
                events["exit_early"] = True
            elif key == keyboard.Key.space and toggle_callback is not None:
                enabled = bool(toggle_callback())
                print(f"Space pressed. DexScrew hand policy {'enabled' if enabled else 'disabled'}.")
        except Exception as exc:
            print(f"Error handling key press: {exc}")

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    return listener, events
