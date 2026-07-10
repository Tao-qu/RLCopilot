# 遥操与 ACT

本目录对应 LeVR/LeFranX 遥操系统，并额外加入 DexScrew hand policy trigger。主流程脚本位于：

```text
teleoperation/scripts/dexscrew_dual_robot/
```

所有命令默认从 `teleoperation/` 运行。

```bash
cd /home/taoqu/Desktop/RLCopilot/teleoperation
```

## 编译运行前组件

构建 Franka/XHand Python 扩展：

```bash
cd franka_xhand_teleoperator
pip install -e .
cd ..
```

构建 Franka TCP server：

```bash
cd franka_server
bash build.sh /path/to/libfranka/install
cd ..
```

启动 Franka server。参数是 Franka robot hostname/IP，服务默认监听本机 `5000` 端口：

```bash
./franka_server/build/franka_server 192.168.18.1
```

VR 端口转发：

```bash
adb reverse tcp:8000 tcp:8000
```

## RL policy 权重

`DexScrewHandPolicyExecutor` 默认从以下目录读取 TorchScript policy：

```text
src/dexscrew/checkpoints/screwdriver.pt
src/dexscrew/checkpoints/nut_bolt.pt
```

也可以运行时显式指定：

```bash
--policy-checkpoint /path/to/screwdriver.pt
--hand-policy-checkpoint /path/to/screwdriver.pt
```

## Hybrid VR Teleoperation

直接运行 VR 遥操，并用空格键切换手部 RL policy：

```bash
python scripts/dexscrew_dual_robot/dual_vr_teleoperator.py \
  --robot-ip 127.0.0.1 \
  --robot-port 5000 \
  --serial-port /dev/ttyUSB0 \
  --baud-rate 3000000 \
  --vr-port 8000 \
  --fps 30 \
  --policy screwdriver \
  --policy-checkpoint src/dexscrew/checkpoints/screwdriver.pt
```

交互键：

- `Space`：开启或关闭 DexScrew hand policy。
- `Esc` 或 `Ctrl+C`：停止。

运行逻辑：

- arm action 始终来自 VR teleoperation。
- policy 关闭时，hand action 来自 VR hand retargeting。
- policy 开启时，hand action 来自 TorchScript DexScrew policy。
- `policy_trigger` 只用于数据集记录和 ACT 学习，发送给真实机器人前会被过滤。

## 数据采集

采集带 `policy_trigger` 的 LeRobot dataset：

```bash
python scripts/dexscrew_dual_robot/dual_vr_record.py \
  --dataset-name dual_robot_dexscrew \
  --dataset-root outputs/datasets \
  --num-episodes 20 \
  --episode-time 60 \
  --fps 30 \
  --camera tpv=/dev/video18 \
  --robot-ip 127.0.0.1 \
  --robot-port 5000 \
  --serial-port /dev/ttyUSB0 \
  --baud-rate 3000000 \
  --vr-port 8000 \
  --policy screwdriver \
  --policy-checkpoint src/dexscrew/checkpoints/screwdriver.pt
```

采集时动作维度固定为 20：

```text
7 arm joints + 12 hand joints + 1 policy_trigger
```

键盘控制：

- `Space`：切换是否由 RL policy 接管手部。
- `Right`：结束当前 episode 并保存。
- `Left`：结束当前 episode 并重录。
- `Esc`：停止采集。

## ACT 训练

训练带 trigger 输出的 ACT：

```bash
python scripts/dexscrew_dual_robot/train_act_policy.py \
  --dataset-path outputs/datasets/dual_robot_dexscrew \
  --output-dir outputs/policy/dual_robot_act_dexscrew \
  --job-name dual_robot_act_dexscrew \
  --repo-id dual_robot_act_dexscrew \
  --device cuda \
  --batch-size 16 \
  --steps 100000 \
  --save-freq 10000 \
  --chunk-size 8 \
  --n-action-steps 8
```

训练脚本会检查：

- action shape 必须是 `(20,)`。
- action names 必须等于 `ACTION_KEYS_WITH_TRIGGER`。
- 最后一维必须是 `policy_trigger`。

## ACT 部署

部署时 ACT 输出完整动作；脚本会读取 `policy_trigger` 并路由手部动作：

```bash
python scripts/dexscrew_dual_robot/dual_robot_deploy_act.py \
  --policy-path outputs/policy/dual_robot_act_dexscrew \
  --dataset-path outputs/datasets/dual_robot_dexscrew \
  --robot-ip 127.0.0.1 \
  --robot-port 5000 \
  --serial-port /dev/ttyUSB0 \
  --baud-rate 3000000 \
  --camera tpv=/dev/video18 \
  --fps 30 \
  --trigger-threshold 0.5 \
  --hand-policy screwdriver \
  --hand-policy-checkpoint src/dexscrew/checkpoints/screwdriver.pt \
  --device cuda
```

部署逻辑：

- `policy_trigger <= threshold`：arm 和 hand 都使用 ACT 输出。
- `policy_trigger > threshold`：arm 使用 ACT 输出，hand 改用 DexScrew RL policy 输出。

## 旧脚本说明

`teleoperation/scripts/dual_robot/`、`scripts/franka_fer/`、`scripts/xhand/` 保留了更基础的 LeVR/LeRobot 工作流，适合单独调试 Franka、XHand、DP/ACT 或 dataset replay。毕业设计主流程优先使用 `scripts/dexscrew_dual_robot/`。
