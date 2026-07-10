# Teleoperation

本目录包含 VR 遥操、Franka + XHand 硬件控制、LeRobot/ACT 数据采集和 DexScrew hand policy trigger 集成代码。

主要入口：

- `scripts/dexscrew_dual_robot/dual_vr_teleoperator.py`：VR 遥操 + 空格键触发 RL hand policy。
- `scripts/dexscrew_dual_robot/dual_vr_record.py`：采集带 `policy_trigger` 的 LeRobot dataset。
- `scripts/dexscrew_dual_robot/train_act_policy.py`：训练带 trigger 输出的 ACT。
- `scripts/dexscrew_dual_robot/dual_robot_deploy_act.py`：部署 ACT，并在 trigger 激活时用 RL policy 接管手部。

详细说明：

- [环境配置](../docs/ENVIRONMENT.md)
- [遥操与 ACT](../docs/TELEOPERATION.md)
- [运行脚本索引](../docs/SCRIPTS.md)
- [Codebase 结构](../docs/CODEBASE.md)
