# RLCopilot

本科毕业设计项目：面向灵巧操作的强化学习增强遥操与层次化模仿学习系统。

本代码库把两个方向合并到同一个工程结构中：

- `sensorimotor_policy/`：来自 DexScrew / Learning Dexterous Manipulation Skills from Imperfect Simulations 的仿真强化学习训练、student policy 导出和 XHand 部署代码。
- `teleoperation/`：来自 LeFranX / LeVR 的 VR 遥操、Franka + XHand 控制、LeRobot/ACT 数据采集与策略部署代码。

核心目标是把仿真中两阶段强化学习得到的 XHand sensorimotor policy 融入 VR 遥操流程，并让 ACT 模仿学习策略额外输出 `policy_trigger`，用于在部署时触发手部 RL policy。

## 文档入口

- [Codebase 结构](docs/CODEBASE.md)：项目目录、模块职责、数据流和关键接口。
- [环境配置](docs/ENVIRONMENT.md)：teleoperation 环境、policy 训练环境、硬件和外部产物准备。
- [遥操与 ACT](docs/TELEOPERATION.md)：VR 遥操、带 trigger 的数据采集、ACT 训练和部署。
- [Policy 训练](docs/POLICY_TRAINING.md)：teacher PPO、student ProprioAdapt、TorchScript 导出和 XHand 单独部署。
- [运行脚本索引](docs/SCRIPTS.md)：所有主要脚本、参数和常用命令。

## 推荐工作流

1. 在 `sensorimotor_policy/` 中训练 teacher policy。
2. 用 teacher checkpoint 继续训练 ProprioAdapt student policy。
3. 导出 student TorchScript 权重，例如 `screwdriver.pt` 或 `nut_bolt.pt`。
4. 将导出的 `.pt` 放到 `teleoperation/src/dexscrew/checkpoints/`。
5. 运行 `teleoperation/scripts/dexscrew_dual_robot/dual_vr_record.py`，用空格键在 VR 手控和 RL 手部 policy 之间切换，同时把 `policy_trigger` 记录进 LeRobot dataset。
6. 运行 `teleoperation/scripts/dexscrew_dual_robot/train_act_policy.py` 训练带 trigger 输出的 ACT。
7. 运行 `teleoperation/scripts/dexscrew_dual_robot/dual_robot_deploy_act.py` 部署 ACT；当 ACT 输出的 trigger 超过阈值时，手部动作由 RL policy 接管。

## 当前仓库边界

本目录保留源码、配置和必要机器人模型资源。以下内容没有放入仓库，需要运行前自行准备：

- `.git` 相关文件。
- 训练输出、dataset、ACT checkpoint、TensorBoard/WandB 日志。
- DexScrew student policy 权重 `.pt`。
- Isaac Gym native bindings，例如 `isaacgym/python/isaacgym/_bindings/linux-x86_64`。
- XHand controller wheel 或系统 SDK。
- 完整 LeRobot 安装；本仓库只保留项目定制的 LeRobot 扩展代码。
