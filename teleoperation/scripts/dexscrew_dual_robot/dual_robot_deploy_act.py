#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from common import infer_dataset_path_from_train_config, parse_camera_specs, resolve_pretrained_model_dir, setup_python_paths

setup_python_paths()

from dexscrew import ACTION_KEYS_WITH_TRIGGER, DexScrewHandPolicyExecutor, EXPECTED_ACTION_DIM_WITH_TRIGGER, TRIGGER_KEY, available_policy_names, extract_hand_positions_xhand, init_hybrid_keyboard_listener
from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import build_dataset_frame
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.utils import make_robot_action
from lerobot.robots.franka_fer.franka_fer_config import FrankaFERConfig
from lerobot.robots.franka_fer_xhand.franka_fer_xhand import FrankaFERXHand
from lerobot.robots.franka_fer_xhand.franka_fer_xhand_config import FrankaFERXHandConfig
from lerobot.robots.xhand.xhand_config import XHandConfig
from lerobot.utils.constants import OBS_STR
from lerobot.utils.control_utils import predict_action
from lerobot.utils.utils import get_safe_torch_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy ACT with DexScrew hand trigger routing")
    parser.add_argument("--policy-path", type=Path, required=True, help="Run directory, checkpoint directory, or pretrained_model directory")
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--robot-ip", default="192.168.18.1")
    parser.add_argument("--robot-port", type=int, default=5000)
    parser.add_argument("--serial-port", default="/dev/ttyUSB0")
    parser.add_argument("--baud-rate", type=int, default=3000000)
    parser.add_argument("--camera", action="append", default=None, help="Repeatable KEY=DEVICE camera spec")
    parser.add_argument("--camera-width", type=int, default=320)
    parser.add_argument("--camera-height", type=int, default=240)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--trigger-threshold", type=float, default=0.5)
    parser.add_argument("--hand-policy", choices=available_policy_names(), default="screwdriver")
    parser.add_argument("--hand-policy-checkpoint", type=str, default=None)
    parser.add_argument("--hand-policy-device", default="cpu")
    parser.add_argument("--hand-policy-query-every", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-home", action="store_true")
    return parser.parse_args()


def load_dataset(dataset_path: Path) -> LeRobotDataset:
    dataset = LeRobotDataset(repo_id=dataset_path.name, root=dataset_path)
    action_feature = dataset.meta.features["action"]
    if tuple(action_feature["shape"]) != (EXPECTED_ACTION_DIM_WITH_TRIGGER,):
        raise ValueError(f"Expected action shape {(EXPECTED_ACTION_DIM_WITH_TRIGGER,)}, got {action_feature['shape']}")
    if action_feature["names"] != ACTION_KEYS_WITH_TRIGGER:
        raise ValueError(f"Unexpected action ordering: {action_feature['names']}")
    return dataset


def main() -> int:
    args = parse_args()
    pretrained_model_dir = resolve_pretrained_model_dir(args.policy_path)

    dataset_path = args.dataset_path
    if dataset_path is None:
        dataset_path = infer_dataset_path_from_train_config(pretrained_model_dir)
    if dataset_path is None:
        raise ValueError("Could not infer dataset path from train_config.json. Please pass --dataset-path explicitly.")
    dataset_path = dataset_path.expanduser().resolve()
    dataset = load_dataset(dataset_path)

    policy_cfg = ACTConfig.from_pretrained(pretrained_model_dir)
    policy_cfg.device = args.device
    policy_cfg.pretrained_path = pretrained_model_dir
    policy = make_policy(policy_cfg, ds_meta=dataset.meta)
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg, dataset_stats=dataset.meta.stats)

    camera_devices = parse_camera_specs(args.camera or ["tpv=/dev/video0"])
    required_camera_keys = [key.removeprefix("observation.images.") for key in policy.config.image_features]
    missing_cameras = [key for key in required_camera_keys if key not in camera_devices]
    if missing_cameras:
        raise ValueError(f"Missing camera specs for policy inputs: {missing_cameras}")

    cameras = {
        name: OpenCVCameraConfig(
            index_or_path=device,
            fps=args.fps,
            width=args.camera_width,
            height=args.camera_height,
            color_mode=ColorMode.RGB,
        )
        for name, device in camera_devices.items()
        if name in required_camera_keys
    }

    robot = FrankaFERXHand(
        FrankaFERXHandConfig(
            arm_config=FrankaFERConfig(
                server_ip=args.robot_ip,
                server_port=args.robot_port,
                home_position=[0, -0.785, 0, -2.356, 0, 1.571, -0.9],
                cameras={},
            ),
            hand_config=XHandConfig(
                protocol="RS485",
                serial_port=args.serial_port,
                baud_rate=args.baud_rate,
                hand_id=0,
                control_frequency=float(args.fps),
                cameras={},
            ),
            cameras=cameras,
            synchronize_actions=True,
            action_timeout=0.2,
            check_arm_hand_collision=True,
            emergency_stop_both=True,
        )
    )
    hand_executor = DexScrewHandPolicyExecutor(
        policy_name=args.hand_policy,
        checkpoint_path=args.hand_policy_checkpoint,
        device=args.hand_policy_device,
        query_every_steps=args.hand_policy_query_every,
    )

    listener = None
    try:
        print(f"Loading ACT checkpoint from {pretrained_model_dir}")
        print(f"Using dataset stats from {dataset_path}")

        robot.connect(calibrate=False)
        if not args.skip_home:
            print("Homing robot...")
            robot.reset_to_home()
            time.sleep(2.0)

        listener, events = init_hybrid_keyboard_listener()
        dt = 1.0 / float(args.fps)
        device = get_safe_torch_device(policy.config.device)
        policy.reset()

        frame_idx = 0
        while True:
            if events["stop_recording"] or events["exit_early"]:
                break

            start_t = time.perf_counter()
            observation = robot.get_observation()
            observation_frame = build_dataset_frame(dataset.features, observation, prefix=OBS_STR)
            observation_frame = {
                key: value for key, value in observation_frame.items() if key in policy.config.input_features
            }
            action_values = predict_action(
                observation=observation_frame,
                policy=policy,
                device=device,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=policy.config.use_amp,
                task=None,
                robot_type=getattr(robot, "robot_type", robot.name),
            )
            raw_action = make_robot_action(action_values, dataset.features)

            trigger_value = float(raw_action[TRIGGER_KEY])
            trigger_active = trigger_value > args.trigger_threshold
            arm_action = {key: value for key, value in raw_action.items() if key.startswith("arm_")}

            if trigger_active:
                if not hand_executor.enabled:
                    hand_executor.set_enabled(True, extract_hand_positions_xhand(observation))
                hand_action = hand_executor.step_as_action_dict(observation, action_prefix="hand_")
            else:
                if hand_executor.enabled:
                    hand_executor.set_enabled(False)
                hand_action = {key: value for key, value in raw_action.items() if key.startswith("hand_")}

            robot.send_action({**arm_action, **hand_action})

            if frame_idx % args.fps == 0:
                mode = "policy" if trigger_active else "act"
                print(f"frame={frame_idx} trigger={trigger_value:.3f} hand_mode={mode}")

            sleep_time = dt - (time.perf_counter() - start_t)
            if sleep_time > 0:
                time.sleep(sleep_time)
            frame_idx += 1
    except KeyboardInterrupt:
        pass
    finally:
        if listener is not None:
            listener.stop()
        try:
            if robot.is_connected:
                robot.stop()
                robot.disconnect()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
