# 运行脚本索引

## Policy 训练脚本

| 脚本 | 作用 | 常用命令 |
| --- | --- | --- |
| `sensorimotor_policy/scripts/screwdriver_teacher.sh` | 训练 screwdriver teacher PPO | `bash scripts/screwdriver_teacher.sh 0 0 exp_teacher` |
| `sensorimotor_policy/scripts/nutbolt_teacher.sh` | 训练 nut-bolt teacher PPO | `bash scripts/nutbolt_teacher.sh 0 0 exp_teacher` |
| `sensorimotor_policy/scripts/screwdriver_student_padapt.sh` | 训练 screwdriver ProprioAdapt student | `bash scripts/screwdriver_student_padapt.sh 0 0 exp_student checkpoint=outputs/.../last.pth` |
| `sensorimotor_policy/scripts/nutbolt_student_padapt.sh` | 训练 nut-bolt ProprioAdapt student | `bash scripts/nutbolt_student_padapt.sh 0 0 exp_student checkpoint=outputs/.../last.pth` |
| `sensorimotor_policy/scripts/convert_student_jit.sh` | 导出 TorchScript `.pt` | `bash scripts/convert_student_jit.sh 0 0 export screwdriver.pt train.load_path=outputs/.../model_best.ckpt` |
| `sensorimotor_policy/scripts/vis_*` | 可视化 teacher/student | `bash scripts/vis_screwdriver_teacher.sh 0 0 vis` |
| `sensorimotor_policy/xhand-deploy/xhand_deploy.py` | XHand 单独运行 RL hand policy | `python xhand_deploy.py` |

Policy 脚本从 `sensorimotor_policy/` 运行。

## 遥操硬件脚本

| 脚本 | 作用 | 常用命令 |
| --- | --- | --- |
| `teleoperation/franka_server/build.sh` | 编译 Franka TCP server | `bash build.sh /path/to/libfranka/install` |
| `teleoperation/franka_server/build/franka_server` | 启动 Franka server | `./build/franka_server 192.168.18.1` |
| `teleoperation/scripts/xhand/xhand_vr_teleoperator.py` | 单独测试 XHand VR retargeting | `python scripts/xhand/xhand_vr_teleoperator.py` |
| `teleoperation/scripts/franka_fer/franka_vr_teleoperator.py` | 单独测试 Franka VR teleoperation | `python scripts/franka_fer/franka_vr_teleoperator.py` |

遥操脚本从 `teleoperation/` 运行。

## 毕设主流程脚本

| 脚本 | 作用 | 常用命令 |
| --- | --- | --- |
| `teleoperation/scripts/dexscrew_dual_robot/dual_vr_teleoperator.py` | VR 遥操 + 空格触发 RL hand policy | `python scripts/dexscrew_dual_robot/dual_vr_teleoperator.py --policy-checkpoint src/dexscrew/checkpoints/screwdriver.pt` |
| `teleoperation/scripts/dexscrew_dual_robot/dual_vr_record.py` | 采集带 `policy_trigger` 的 LeRobot dataset | `python scripts/dexscrew_dual_robot/dual_vr_record.py --dataset-name dual_robot_dexscrew --policy-checkpoint src/dexscrew/checkpoints/screwdriver.pt` |
| `teleoperation/scripts/dexscrew_dual_robot/train_act_policy.py` | 训练带 trigger 输出的 ACT | `python scripts/dexscrew_dual_robot/train_act_policy.py --dataset-path outputs/datasets/dual_robot_dexscrew` |
| `teleoperation/scripts/dexscrew_dual_robot/dual_robot_deploy_act.py` | 部署 ACT，并按 trigger 路由手部 RL policy | `python scripts/dexscrew_dual_robot/dual_robot_deploy_act.py --policy-path outputs/policy/dual_robot_act_dexscrew --dataset-path outputs/datasets/dual_robot_dexscrew` |

## 常用参数

遥操与采集：

- `--robot-ip`：Franka server 地址。若 server 和脚本同机，常用 `127.0.0.1`。
- `--robot-port`：Franka server 端口，默认 `5000`。
- `--serial-port`：XHand RS485 串口，默认 `/dev/ttyUSB0`。
- `--baud-rate`：XHand 波特率，默认 `3000000`。
- `--vr-port`：VR TCP 端口，默认 `8000`。
- `--fps`：控制频率。
- `--policy` / `--hand-policy`：`screwdriver` 或 `nut_bolt`。
- `--policy-checkpoint` / `--hand-policy-checkpoint`：TorchScript hand policy 路径。
- `--camera KEY=DEVICE`：摄像头输入，可重复传入，例如 `--camera tpv=/dev/video18`。

ACT：

- `--dataset-path`：LeRobot dataset 路径。
- `--output-dir`：训练输出路径。
- `--policy-path`：ACT 部署时的 run/checkpoint/pretrained_model 路径。
- `--trigger-threshold`：ACT 输出 trigger 的触发阈值，默认 `0.5`。
- `--device`：ACT 运行设备，通常 `cuda` 或 `cpu`。

Policy 训练：

- `GPUS`：脚本第 1 个位置参数，例如 `0`。
- `SEED`：脚本第 2 个位置参数。
- `CACHE`：脚本第 3 个位置参数，用于输出目录。
- 后续参数全部作为 Hydra override 传给 `train.py` 或 `student_eval.py`。
