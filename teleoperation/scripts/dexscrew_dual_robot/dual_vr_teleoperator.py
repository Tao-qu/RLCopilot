#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
import time

from common import setup_python_paths

setup_python_paths()

from dexscrew import DexScrewHandPolicyExecutor, DexScrewHybridTeleoperator, TriggerFilteredRobot, available_policy_names, init_hybrid_keyboard_listener
from lerobot.robots.franka_fer.franka_fer_config import FrankaFERConfig
from lerobot.robots.franka_fer_xhand.franka_fer_xhand import FrankaFERXHand
from lerobot.robots.franka_fer_xhand.franka_fer_xhand_config import FrankaFERXHandConfig
from lerobot.robots.xhand.xhand_config import XHandConfig
from lerobot.teleoperators.franka_fer_xhand_vr.config_franka_fer_xhand_vr import FrankaFERXHandVRTeleoperatorConfig
from lerobot.teleoperators.franka_fer_xhand_vr.franka_fer_xhand_vr_teleoperator import FrankaFERXHandVRTeleoperator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid VR teleoperation with DexScrew hand policy toggle")
    parser.add_argument("--robot-ip", default="192.168.18.1")
    parser.add_argument("--robot-port", type=int, default=5000)
    parser.add_argument("--serial-port", default="/dev/ttyUSB0")
    parser.add_argument("--baud-rate", type=int, default=3000000)
    parser.add_argument("--vr-port", type=int, default=8000)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--policy", choices=available_policy_names(), default="screwdriver")
    parser.add_argument("--policy-checkpoint", type=str, default=None)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--policy-query-every", type=int, default=1)
    parser.add_argument("--skip-home", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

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
            cameras={},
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
    hand_executor = DexScrewHandPolicyExecutor(
        policy_name=args.policy,
        checkpoint_path=args.policy_checkpoint,
        device=args.policy_device,
        query_every_steps=args.policy_query_every,
    )
    teleop = DexScrewHybridTeleoperator(base_teleop=base_teleop, hand_executor=hand_executor)
    filtered_robot = TriggerFilteredRobot(robot)

    listener = None
    try:
        print("Connecting robot...")
        robot.connect(calibrate=False)
        if not args.skip_home:
            print("Homing robot...")
            robot.reset_to_home()
            time.sleep(2.0)

        print("Connecting VR teleoperator...")
        teleop.connect(calibrate=False)
        teleop.set_robot(robot)
        time.sleep(2.0)
        teleop.reset_initial_pose()

        listener, events = init_hybrid_keyboard_listener(teleop.toggle_policy)

        print("Hybrid teleoperation started")
        print("Space: toggle DexScrew hand policy")
        print("Esc/Ctrl+C: stop")

        dt = 1.0 / float(args.fps)
        frame_idx = 0
        while True:
            if events["stop_recording"] or events["exit_early"]:
                break

            start_t = time.perf_counter()
            action = teleop.get_action()
            filtered_robot.send_action(action)

            if frame_idx % args.fps == 0:
                mode = "policy" if teleop.policy_enabled else "vr"
                print(f"frame={frame_idx} mode={mode}")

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
            if teleop.is_connected:
                teleop.disconnect()
        except Exception:
            pass
        try:
            if robot.is_connected:
                robot.stop()
                robot.disconnect()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
