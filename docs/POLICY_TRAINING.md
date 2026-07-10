# Policy 训练

本目录对应 DexScrew / Learning Dexterous Manipulation Skills from Imperfect Simulations pipeline 的第一阶段：在仿真中训练 XHand sensorimotor policy，并导出可被遥操系统调用的 TorchScript 权重。

所有命令默认从 `sensorimotor_policy/` 运行。

```bash
cd /home/taoqu/Desktop/RLCopilot/sensorimotor_policy
```

## 训练入口

- `train.py`：Hydra 主入口。
- `configs/config.yaml`：全局配置。
- `configs/task/XHandHoraScrewDriver.yaml`：螺丝刀任务。
- `configs/task/XHandHoraNutBolt.yaml`：螺母螺栓任务。
- `configs/train/*.yaml`：PPO/ProprioAdapt 超参数。
- `scripts/*.sh`：常用任务脚本。

`train.py` 已处理无 `.git` 目录的情况；训练时仍会在输出目录生成 `config_*.yaml` 和空的或有效的 `gitdiff.patch`，便于记录配置。

## Teacher PPO

训练 screwdriver teacher：

```bash
bash scripts/screwdriver_teacher.sh 0 0 exp_screwdriver_teacher
```

训练 nut-bolt teacher：

```bash
bash scripts/nutbolt_teacher.sh 0 0 exp_nutbolt_teacher
```

参数含义：

- 第 1 个参数：GPU id，例如 `0` 或 `0,1`。
- 第 2 个参数：seed。
- 第 3 个参数：输出 cache 名称。
- 第 4 个及之后：Hydra override，会原样追加到 `python train.py`。

输出默认位于：

```text
outputs/XHandHoraScrewDriver_teacher/<cache>/
outputs/XHandHoraNutBolt_teacher/<cache>/
```

## Student ProprioAdapt

student 训练默认需要加载 teacher checkpoint。脚本里保留了 `checkpoint=last.pth` 默认值，实际运行时建议显式传入 teacher checkpoint 路径。

Screwdriver：

```bash
bash scripts/screwdriver_student_padapt.sh 0 0 exp_screwdriver_student \
  checkpoint=outputs/XHandHoraScrewDriver_teacher/exp_screwdriver_teacher/last.pth
```

Nut-bolt：

```bash
bash scripts/nutbolt_student_padapt.sh 0 0 exp_nutbolt_student \
  checkpoint=outputs/XHandHoraNutBolt_teacher/exp_nutbolt_teacher/last.pth
```

输出默认位于：

```text
outputs/XHandHoraScrewDriver_student_padapt/<cache>/
outputs/XHandHoraNutBolt_student_padapt/<cache>/
```

## 导出 TorchScript

`student_eval.py` 会加载 student checkpoint，跑少量仿真 step，并导出 TorchScript `.pt`。脚本 `convert_student_jit.sh` 的第 4 个参数是导出的文件名。

Screwdriver：

```bash
bash scripts/convert_student_jit.sh 0 0 export_screwdriver screwdriver.pt \
  train.load_path=outputs/XHandHoraScrewDriver_student_padapt/exp_screwdriver_student/model_best.ckpt
```

Nut-bolt：

```bash
bash scripts/convert_student_jit.sh 0 0 export_nut_bolt nut_bolt.pt \
  task=XHandHoraNutBolt \
  task.env.object.type=screw_trinut \
  train.load_path=outputs/XHandHoraNutBolt_student_padapt/exp_nutbolt_student/model_best.ckpt
```

导出位置：

```text
sensorimotor_policy/outputs/screwdriver.pt
sensorimotor_policy/outputs/nut_bolt.pt
```

复制到遥操默认 checkpoint 目录：

```bash
cp outputs/screwdriver.pt ../teleoperation/src/dexscrew/checkpoints/screwdriver.pt
cp outputs/nut_bolt.pt ../teleoperation/src/dexscrew/checkpoints/nut_bolt.pt
```

## 可视化和评估

可视化脚本会关闭 headless 或修改渲染相关配置，适合检查训练效果：

```bash
bash scripts/vis_screwdriver_teacher.sh 0 0 vis_screwdriver
bash scripts/vis_screwdriver_student_padapt.sh 0 0 vis_screwdriver_student \
  checkpoint=outputs/XHandHoraScrewDriver_student_padapt/exp_screwdriver_student/model_best.ckpt
```

同理可使用 `vis_nutbolt_teacher.sh` 和 `vis_nutbolt_student_padapt.sh`。

## XHand 单独部署

`xhand-deploy/xhand_deploy.py` 是直接在 XHand 上运行 TorchScript hand policy 的最小部署脚本。默认读取：

```text
xhand-deploy/checkpoints/screwdriver.pt
```

源码整理版没有携带 checkpoint 和 wheel，需要自行准备：

```bash
cd xhand-deploy
pip install -r requirements.txt
python xhand_deploy.py
```

该脚本默认使用 EtherCAT，可根据实际硬件修改 `device_identifier`、`JIT_POLICY_PATH` 和 `SCREWDRIVER`。

## 常用 Hydra override

- `headless=True`：无窗口训练。
- `headless=False`：打开 viewer。
- `task.env.numEnvs=48`：调整并行环境数量。
- `wandb_activate=True`：启用 WandB。
- `train.ppo.output_name=...`：指定输出目录。
- `checkpoint=...`：恢复训练 checkpoint。
- `train.load_path=...`：测试或导出时加载 checkpoint。
