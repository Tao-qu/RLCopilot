# 环境配置

本项目建议使用两个 Python 环境：一个面向遥操和 ACT，另一个面向 Isaac Gym policy 训练。这样可以避免 dex-retargeting/LeRobot 的新依赖和 Isaac Gym 的 Python 3.7/CUDA 依赖互相冲突。

## 目录变量

```bash
export RLCOPILOT_ROOT=/home/taoqu/Desktop/RLCopilot
export LEROBOT_ROOT=/home/taoqu/Desktop/lerobot
```

## 遥操与 ACT 环境

推荐 Python 3.10 或 3.11。

```bash
conda create -n rlcopilot-teleop python=3.10
conda activate rlcopilot-teleop
cd $RLCOPILOT_ROOT
```

安装完整 LeRobot。当前仓库只保留了和毕业设计相关的 LeRobot 扩展代码，`datasets`、`policies`、`configs` 等上游模块需要来自完整 LeRobot 安装。

```bash
pip install -e $LEROBOT_ROOT
```

安装本项目的本地模块。

```bash
pip install -e teleoperation/vr-dex-retargeting
pip install -e teleoperation/franka_xhand_teleoperator
pip install pynput opencv-python pybind11 numpy torch
```

设置本项目扩展代码路径。

```bash
export PYTHONPATH=$RLCOPILOT_ROOT/teleoperation/src:$RLCOPILOT_ROOT/teleoperation/vr-dex-retargeting/src:$RLCOPILOT_ROOT/teleoperation/franka_xhand_teleoperator:$PYTHONPATH
```

`scripts/dexscrew_dual_robot/common.py` 会优先读取 `LEROBOT_ROOT`，并把完整 LeRobot 与本项目的本地扩展共同加入 `lerobot.__path__`。

Franka server 编译依赖。

```bash
sudo apt install build-essential cmake pkg-config libeigen3-dev
```

还需要系统中已经安装 `libfranka` 和 `ruckig`，`franka_server/build.sh` 支持传入自定义 libfranka 安装路径。

XHand 硬件依赖：

- RS485 或 EtherCAT 设备权限。
- `xhand_controller` Python wheel 或系统 SDK。
- 串口默认值可通过脚本参数 `--serial-port` 和 `--baud-rate` 覆盖。

VR 设备依赖：

- Meta Quest 或兼容 VR hand tracking 输入。
- `adb` 可用。
- 运行前做端口转发，例如 `adb reverse tcp:8000 tcp:8000`。

## Policy 训练环境

DexScrew/Isaac Gym 更适合单独环境，推荐使用仓库内的 Isaac Gym conda 配置作为起点。

```bash
conda env create -f $RLCOPILOT_ROOT/sensorimotor_policy/isaacgym/python/rlgpu_conda_env.yml
conda activate rlgpu
cd $RLCOPILOT_ROOT/sensorimotor_policy
pip install -r requirements.txt
```

安装本地 policy 包。

```bash
export PYTHONPATH=$RLCOPILOT_ROOT/sensorimotor_policy:$RLCOPILOT_ROOT/sensorimotor_policy/isaacgym/python:$PYTHONPATH
```

Isaac Gym native binding 没有放入本源码目录。运行训练前需要从你的 Isaac Gym 安装包恢复或安装：

```bash
cd $RLCOPILOT_ROOT/sensorimotor_policy/isaacgym/python
pip install -e .
```

如果运行时报 `gym_37.so`、`libPhysXGpu_64.so` 或 `_bindings/linux-x86_64` 缺失，说明 Isaac Gym native binding 尚未准备好。把官方 Isaac Gym 包里的 `python/isaacgym/_bindings/linux-x86_64` 放回对应目录，或直接使用完整 Isaac Gym 安装路径。

## 权重和外部产物

本源码整理版不包含训练 checkpoint 和部署权重。常用位置如下：

```text
sensorimotor_policy/outputs/
teleoperation/outputs/datasets/
teleoperation/outputs/policy/
teleoperation/src/dexscrew/checkpoints/
```

部署前至少需要一个 TorchScript hand policy：

```text
teleoperation/src/dexscrew/checkpoints/screwdriver.pt
teleoperation/src/dexscrew/checkpoints/nut_bolt.pt
```

也可以在运行脚本时通过 `--policy-checkpoint` 或 `--hand-policy-checkpoint` 指定其他路径。

## 快速检查

遥操环境：

```bash
python -c "import lerobot; import dex_retargeting; import weighted_ik_bridge; import vr_message_router"
```

Policy 环境：

```bash
python -c "import isaacgym; import dexscrew; import torch"
```

如果第二条失败，优先检查 Isaac Gym native binding、CUDA 驱动和当前 conda 环境的 Python 版本。
