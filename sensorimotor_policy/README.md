# Sensorimotor Policy

本目录包含 DexScrew 仿真强化学习训练、ProprioAdapt student policy、TorchScript 导出和 XHand 单独部署代码。

主要入口：

- `train.py`：Hydra 训练入口。
- `student_eval.py`：加载 student checkpoint 并导出 TorchScript `.pt`。
- `scripts/screwdriver_teacher.sh`：训练 screwdriver teacher PPO。
- `scripts/screwdriver_student_padapt.sh`：训练 screwdriver student。
- `scripts/nutbolt_teacher.sh`：训练 nut-bolt teacher PPO。
- `scripts/nutbolt_student_padapt.sh`：训练 nut-bolt student。
- `scripts/convert_student_jit.sh`：导出部署用 TorchScript policy。

详细说明：

- [环境配置](../docs/ENVIRONMENT.md)
- [Policy 训练](../docs/POLICY_TRAINING.md)
- [运行脚本索引](../docs/SCRIPTS.md)
- [Codebase 结构](../docs/CODEBASE.md)
