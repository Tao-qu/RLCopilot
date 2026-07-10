#!/usr/bin/env python3

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

from common import PROJECT_ROOT, parse_camera_specs, setup_python_paths

setup_python_paths()

from dexscrew import ACTION_KEYS_WITH_TRIGGER, DexScrewHandPolicyExecutor, DexScrewHybridTeleoperator, TriggerFilteredRobot, available_policy_names, init_hybrid_keyboard_listener
from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import combine_feature_dicts, hw_to_dataset_features
from lerobot.processor import make_default_processors
from lerobot.robots.franka_fer.franka_fer_config import FrankaFERConfig
from lerobot.robots.franka_fer_xhand.franka_fer_xhand import FrankaFERXHand
from lerobot.robots.franka_fer_xhand.franka_fer_xhand_config import FrankaFERXHandConfig
from lerobot.robots.xhand.xhand_config import XHandConfig
from lerobot.scripts.lerobot_record import record_loop
from lerobot.teleoperators.franka_fer_xhand_vr.config_franka_fer_xhand_vr import FrankaFERXHandVRTeleoperatorConfig
from lerobot.teleoperators.franka_fer_xhand_vr.franka_fer_xhand_vr_teleoperator import FrankaFERXHandVRTeleoperator
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import init_rerun

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record dual-arm data with DexScrew hand trigger")
    parser.add_argument("--dataset-name", default="dual_robot_dexscrew")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "outputs" / "datasets")
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--episode-time", type=float, default=60.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--task", default="Teleoperate dual robot with optional DexScrew hand policy")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-overwrite", action="store_true")
    parser.add_argument("--display-data", action="store_true")
    parser.add_argument("--camera", action="append", default=None, help="Repeatable KEY=DEVICE camera spec")
    parser.add_argument("--camera-width", type=int, default=320)
    parser.add_argument("--camera-height", type=int, default=240)
    parser.add_argument("--robot-ip", default="192.168.18.1")
    parser.add_argument("--robot-port", type=int, default=5000)
    parser.add_argument("--serial-port", default="/dev/ttyUSB0")
    parser.add_argument("--baud-rate", type=int, default=3000000)
    parser.add_argument("--vr-port", type=int, default=8000)
    parser.add_argument("--policy", choices=available_policy_names(), default="screwdriver")
    parser.add_argument("--policy-checkpoint", type=str, default=None)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--policy-query-every", type=int, default=1)
    return parser.parse_args()


def load_or_create_dataset(
    dataset_path: Path,
    *,
    dataset_name: str,
    fps: int,
    features: dict,
    robot_type: str,
    use_videos: bool,
    resume: bool,
    force_overwrite: bool,
) -> LeRobotDataset:
    if dataset_path.exists():
        if resume:
            logger.info("Resuming dataset from %s", dataset_path)
            return LeRobotDataset(repo_id=dataset_name, root=dataset_path)
        if not force_overwrite:
            raise FileExistsError(
                f"Dataset path already exists: {dataset_path}. Use --resume or --force-overwrite."
            )
        shutil.rmtree(dataset_path)

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    return LeRobotDataset.create(
        repo_id=dataset_name,
        root=dataset_path,
        fps=fps,
        features=features,
        robot_type=robot_type,
        use_videos=use_videos,
        image_writer_threads=4,
    )


def main() -> int:
    args = parse_args()
    init_logging()

    camera_devices = parse_camera_specs(args.camera or ["tpv=/dev/video18"])
    cameras = {
        name: OpenCVCameraConfig(
            index_or_path=device,
            fps=args.fps,
            width=args.camera_width,
            height=args.camera_height,
            color_mode=ColorMode.RGB,
        )
        for name, device in camera_devices.items()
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
    base_teleop = FrankaFERXHandVRTeleoperator(
        FrankaFERXHandVRTeleoperatorConfig(
            vr_tcp_port=args.vr_port,
            setup_adb=True,
            vr_verbose=False,
            arm_smoothing_factor=0.1,
            manipulability_weight=1.0,
            neutral_distance_weight=2.0,
            current_distance_weight=2.0,
            arm_joint_weights=[1.0] * 7,
            q7_min=-2.8973,
            q7_max=2.8973,
            hand_robot_name="xhand_right",
            hand_retargeting_type="dexpilot",
            hand_type="right",
            hand_control_frequency=float(args.fps),
            hand_smoothing_alpha=0.6,
        )
    )
    teleop = DexScrewHybridTeleoperator(
        base_teleop=base_teleop,
        hand_executor=DexScrewHandPolicyExecutor(
            policy_name=args.policy,
            checkpoint_path=args.policy_checkpoint,
            device=args.policy_device,
            query_every_steps=args.policy_query_every,
        ),
    )
    filtered_robot = TriggerFilteredRobot(robot)

    if list(teleop.action_features) != ACTION_KEYS_WITH_TRIGGER:
        raise ValueError(f"Unexpected action key order: {list(teleop.action_features)}")

    dataset_features = combine_feature_dicts(
        hw_to_dataset_features(teleop.action_features, ACTION),
        hw_to_dataset_features(robot.observation_features, OBS_STR),
    )

    dataset_path = args.dataset_root / args.dataset_name
    dataset = load_or_create_dataset(
        dataset_path,
        dataset_name=args.dataset_name,
        fps=args.fps,
        features=dataset_features,
        robot_type=robot.name,
        use_videos=True,
        resume=args.resume,
        force_overwrite=args.force_overwrite,
    )

    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()

    listener = None
    try:
        logger.info("Connecting robot...")
        robot.connect(calibrate=False)
        if args.display_data:
            init_rerun(session_name="dual_vr_record_dexscrew")

        listener, events = init_hybrid_keyboard_listener(teleop.toggle_policy)

        recorded_episodes = 0
        while recorded_episodes < args.num_episodes and not events["stop_recording"]:
            current_episode = recorded_episodes + 1
            print(f"\n=== Preparing episode {current_episode}/{args.num_episodes} ===")

            if teleop.is_connected:
                teleop.disconnect()

            robot.reset_to_home()
            time.sleep(2.0)
            input("Press ENTER to start this episode...")

            teleop.connect(calibrate=False)
            teleop.set_robot(robot)
            teleop.set_policy_enabled(False)
            time.sleep(2.0)
            teleop.reset_initial_pose()
            log_say(f"Recording episode {current_episode}")

            record_loop(
                robot=filtered_robot,
                events=events,
                fps=args.fps,
                teleop_action_processor=teleop_action_processor,
                robot_action_processor=robot_action_processor,
                robot_observation_processor=robot_observation_processor,
                dataset=dataset,
                teleop=teleop,
                control_time_s=args.episode_time,
                single_task=args.task,
                display_data=args.display_data,
            )

            if events["rerecord_episode"]:
                logger.info("Re-record requested, discarding current episode buffer")
                events["rerecord_episode"] = False
                events["exit_early"] = False
                dataset.clear_episode_buffer()
                continue

            dataset.save_episode()
            recorded_episodes += 1
            logger.info("Saved episode %d", recorded_episodes)
            events["exit_early"] = False

            if teleop.is_connected:
                teleop.disconnect()

        logger.info("Finished recording. Episodes saved: %d", recorded_episodes)
        logger.info("Dataset path: %s", dataset.root)
    finally:
        if listener is not None:
            listener.stop()
        try:
            if teleop.is_connected:
                teleop.disconnect()
        except Exception:
            pass
        try:
            if robot.is_connected:
                robot.disconnect()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
