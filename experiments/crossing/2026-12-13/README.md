# 12 月 13 日连续复训归档

[结果与问题](REPORT.md) · [配对与复训计划](../../../docs/plans/2026-12-12-visfly-crossing-replication.md)

从仓库根目录执行。源模型、原始轨迹和录像只保留在本机。分析依赖上一轮冻结权重和本轮全部运行目录。先用 43，再按 61000–61099 实测结果触发 42。首轮因 GPU 挂起恢复故障中断，原始日志在 `peer-clearance-replication/seed43-continuous`，正式成果全部位于其同级目录 `retry1`。

```bash
R="$HOME/research/VisFly-local-setup-20261113"
U="$R/peer-clearance-replication/retry1"
E=experiments/crossing/2026-11-25
PY="$HOME/miniconda3/envs/visfly/bin/python"
export PYTHONPATH="$R/paper-crossing-20261123/setup/renderer-lib"
export VISFLY_PAPER_RUN="$R/peer-clearance-20261125"
export CROSSING_PREVIOUS="$VISFLY_PAPER_RUN" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
"$PY" -B -m unittest discover -s "$E" -p 'test_*.py' -v
/usr/bin/python3 -B "$E/replication_summary.py" "$U" "$R"
"$PY" -B "$E/replication_figure.py" "$U"
"$PY" -B "$E/trace_separation.py" "$U/seed43-continuous"
for seed in 1002 1031; do
    "$PY" -B "$E/paired_replay.py" "$U/seed43-continuous" --seed "$seed"
done
```

在新目录独立训练时按[原入口](../2026-11-25/README.md)准备作者源码和渲染器链接，使用此目录中 seed43 或 seed42 的 protocol.json。训练前确认 CUDA 可用并保持供电。可用 `systemd-inhibit --what=idle:sleep --mode=block` 包裹耗时命令。禁止把中断段作为连续轨迹。每个种子单独训练 control 与 peer，先交叉核对初始化，完成 run_evaluation.py 和 verify_training.py 后，用 `/usr/bin/python3 -B "$E/rescore_references.py" "$run" "$CROSSING_PREVIOUS" "$PY"` 仅复测该批测试中额外的冻结权重。42 的复测要求同级目录 seed43-continuous 中存有前一次的已锁定选择。旧 42 和连续 43 复测使用各自独立的 references 子目录。不要把链接的历史基线重复计数。

每组的权重和日志在 `$U/seed{43,42}-continuous/train/{control,peer}/`，末权重为 PPO_10008576.zip。首帧、动作、深度和逐子步轨迹在各自评估目录的 seed_*.npz。截面表为 evaluation/sections.csv，汇总 JSON 中每组三个值依次是第 25、50、75 百分位。最小机间距按同时运动线段计算。配对表的差值方向是右组减左组，成功项增加有利，首碰项减少有利。
