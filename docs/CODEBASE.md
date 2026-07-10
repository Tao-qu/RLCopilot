# Codebase 结构

## 顶层结构

```text
RLCopilot/
├── README.md
├── docs/
│   ├── CODEBASE.md
│   ├── ENVIRONMENT.md
│   ├── POLICY_TRAINING.md
│   ├── SCRIPTS.md
│   └── TELEOPERATION.md
├── sensorimotor_policy/
│   ├── train.py
│   ├── student_eval.py
│   ├── configs/
│   ├── scripts/
│   ├── dexscrew/
│   ├── assets/
│   ├── isaacgym/
│   └── xhand-deploy/
└── teleoperation/
    ├── scripts/
    ├── src/
    ├── vr-dex-retargeting/
    ├── franka_xhand_teleoperator/
    └── franka_server/
```

## 模块职责

`sensorimotor_policy/`

- `train.py`：Hydra 训练入口，负责构造 Isaac Gym 任务和 PPO/ProprioAdapt agent。
- `student_eval.py`：加载 student checkpoint，运行短评估，并导出 TorchScript policy。
- `configs/task/`：XHand + screw/nutbolt 任务配置，包含 asset 路径、随机化、奖励和观测维度。
- `configs/train/`：PPO 与 ProprioAdapt 训练配置。
- `scripts/`：teacher 训练、student 训练、可视化、TorchScript 导出脚本。
- `dexscrew/algo/`：PPO、ProprioAdapt 和 policy 网络。
- `dexscrew/tasks/xhand_hora.py`：XHand DexScrew Isaac Gym 环境。
- `assets/`：XHand URDF/mesh 和 screw/nutbolt 任务资产。
- `xhand-deploy/`：单独在 XHand 上运行导出的 TorchScript policy。

`teleoperation/`

- `franka_server/`：C++ Franka TCP 控制服务，默认端口 `5000`。
- `franka_xhand_teleoperator/`：VR message router、Franka IK pybind 扩展。
- `vr-dex-retargeting/`：dex-retargeting 源码和 XHand retargeting 资源。
- `src/lerobot/robots/`：Franka、XHand、Franka+XHand robot 封装。
- `src/lerobot/teleoperators/`：Franka VR、XHand VR、Franka+XHand VR teleoperator。
- `src/dexscrew/`：RL hand policy 融入遥操与 ACT 部署的核心接口。
- `scripts/dexscrew_dual_robot/`：毕业设计主流程脚本。

## 关键接口

`teleoperation/src/dexscrew/schema.py`

- `TRIGGER_KEY = "policy_trigger"`。
- `ACTION_KEYS_WITH_TRIGGER = 7 arm action + 12 hand action + 1 trigger`。
- `EXPECTED_ACTION_DIM_WITH_TRIGGER = 20`。
- ACT 的最后一维动作输出表示是否触发 RL hand policy。

`teleoperation/src/dexscrew/policy_executor.py`

- `DexScrewHandPolicyExecutor` 加载 TorchScript `.pt`。
- 支持 `screwdriver` 和 `nut_bolt` 两个 preset。
- 完成 XHand 关节顺序和 policy 关节顺序转换。
- 根据当前手部观测、proprio history 和 point cloud placeholder 输出下一步手部 target。

`teleoperation/src/dexscrew/hybrid_control.py`

- `DexScrewHybridTeleoperator` 包装原始 Franka+XHand VR teleoperator。
- policy 关闭时：手部动作来自 VR retargeting。
- policy 开启时：手部动作来自 `DexScrewHandPolicyExecutor`。
- 输出动作额外携带 `policy_trigger`，数据采集时保留，真实机器人执行前由 `TriggerFilteredRobot` 移除。

## 系统数据流

```text
DexScrew simulation
  └─ teacher PPO
      └─ student ProprioAdapt
          └─ TorchScript .pt
              └─ DexScrewHandPolicyExecutor

VR hand + arm tracking
  └─ FrankaFERXHandVRTeleoperator
      └─ DexScrewHybridTeleoperator
          ├─ arm action from VR
          ├─ hand action from VR or RL policy
          └─ policy_trigger recorded in dataset

LeRobot dataset with trigger
  └─ ACT training
      └─ ACT deploy
          ├─ trigger <= threshold: hand action from ACT
          └─ trigger > threshold: hand action from RL policy
```

## 运行产物约定

- `sensorimotor_policy/outputs/`：DexScrew 训练输出、checkpoint 和 TorchScript 导出。
- `teleoperation/outputs/datasets/`：LeRobot 遥操数据集。
- `teleoperation/outputs/policy/`：ACT 训练输出。
- `teleoperation/src/dexscrew/checkpoints/`：部署时默认查找的 RL hand policy `.pt` 目录。

这些目录用于本地运行，不属于源码主体。
