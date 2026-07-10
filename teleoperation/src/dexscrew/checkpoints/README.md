# DexScrew Checkpoints

部署脚本默认从本目录读取 TorchScript hand policy：

```text
screwdriver.pt
nut_bolt.pt
```

这些文件由 `sensorimotor_policy/student_eval.py` 或 `sensorimotor_policy/scripts/convert_student_jit.sh` 导出。权重文件不放入源码整理版。

也可以在运行脚本时通过 `--policy-checkpoint` 或 `--hand-policy-checkpoint` 指定其他路径。
