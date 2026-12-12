# 安全起点与机间碰撞终止

两组已完成训练及留出评估。[查看最终结果](REPORT.md) · [问题记录](ISSUES.md)

这组实验检验在三机车库穿缝任务中，将飞行中的机间接触加入训练终止条件，能否提高全队安全通过率。训练直接调用论文同期的 PPO 示例。场景、深度观测、邻机观测、动作、网络、奖励函数及训练超参数都沿用已验收基线。[原版训练入口](https://github.com/SJTU-ViSYS-team/VisFly/blob/7b0a4534b57051fd9b00ab4e561496f9abaacab1/examples/crossing/rl.py) · [基线报告](../2026-11-23/REPORT.md) · [本轮冻结协议](protocol.json)

| 组别 | 起飞约束 | 训练终止 |
|---|---|---|
| 安全起点对照组 `control` | 三对中心距均至少 20 cm | 原版 |
| 机间终止组 `peer` | 与对照组相同 | 新增任意一对中心距低于 20 cm 时全队结束 |

首次起飞和自动复位均调用原版生成器。三对距离中有一对不合格就重新抽取这支队伍。每次控制持续 20 ms，在 8 个实际动力学子步内分别检查两机相对运动线段的最小长度。恰好相切可继续飞行。接触与成功或超时同时出现时，该队记为碰撞，沿用原奖励公式中失败回合的处理。

## 训练与评估

本机旧训练归档是 `/home/ruan/research/VisFly-local-setup-20261113/paper-crossing-20261123`，本轮是同级目录 `peer-clearance-20261125`。以下命令用于在**新的空目录**复现实验。历史源码、资产及渲染器安装步骤见[基线说明](../2026-11-23/README.md)。

```bash
scripts=/home/ruan/research/VisFly/experiments/crossing/2026-11-25
reference=/home/ruan/research/VisFly-local-setup-20261113/paper-crossing-20261123
run=/path/to/new-experiment
visfly_python=/home/ruan/miniconda3/envs/visfly/bin/python
mkdir -p "$run/setup" "$run/train"
ln -s "$reference/source" "$run/source"
ln -s "$reference/setup/renderer-lib" "$run/setup/renderer-lib"
cp "$scripts/protocol.json" "$run/setup/protocol.json"
export PYTHONPATH="$run/setup/renderer-lib" VISFLY_PAPER_RUN="$run"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$visfly_python" "$scripts/test_peer_env.py" -v
"$visfly_python" "$scripts/run_training.py" "$run" control
"$visfly_python" "$scripts/run_training.py" "$run" peer
/usr/bin/python3 "$scripts/run_evaluation.py" "$run" "$reference" --visfly-python "$visfly_python"
```

两组均用种子 42 从零训练。每轮采样 24 个场景 × 3 架飞机 × 256 个控制步，每组完成 543 轮。原版冻结权重、对照权重、机间终止权重均在相同的合法起点和机间终止环境中评估。每种子计一个团队回合，采用确定性动作；逐子步独立核对机间距离、墙体、机库和真实开口。只有三机全部安全穿过开口并越过终点才算成功。

开发集为 1000–1099。先用开发集严格通过数挑选两组各自表现最好的非零检查点，同分时取首碰为机间接触较少者，再同分取较晚者。把入选权重的 SHA-256 写入 `selection.json` 后，才评估 30000–30099 的新留出集。每个训练末权重均接受留出评估。每项测量的 `episodes.csv` 可按种子对应到首碰子步、轨迹、动作、三路真实深度和模型路径。

## 核验与回看

```bash
"$visfly_python" "$scripts/verify_training.py" "$run"
/usr/bin/python3 "$scripts/summarize_pairs.py" "$run"
"$visfly_python" "$scripts/present_results.py" "$run"
/usr/bin/python3 "$scripts/contact_locations.py" "$run"
/usr/bin/python3 "$scripts/archive_results.py" "$run" "$run/results"
```

`training-verification.json` 逐轮核对原始团队事件、TensorBoard、合法复位、优化器更新及终末权重。`paired/paired-metrics.csv` 列出同种子的成功与机间碰撞变化。`figures/paired-case.png` 对齐同一起点下的两组轨迹，并画出实际机间中心距。工作簿导出脚本用带 openpyxl 和 lxml 的 Python 运行，参数为运行目录、原工作簿和新副本路径。

## 11 月 25 日关机恢复

22:47 关机切换系统前，已冻结全部训练和评估。磁盘恢复点为对照组 2,764,800、机间终止组 2,304,000 条交互。两份策略与 Adam 已用作者 PPO 在 CPU 上重新加载并逐项核实。[检查点与开发集实测](results/shutdown-20261125.json) · [开发种子 1000 的地面首碰](results/early-ground-case.json)

12 月 12 日回到 Ubuntu 后，先用 `bash "$scripts/resume_ubuntu.sh" "$run" --check` 核验，再用 `--start` 启动两组续训和后续评估。此处 `run` 指原实验归档。该入口仅供这次中断使用，已启动或已完成的目录请勿再次启动。

训练保留策略、Adam、累计步数和成功窗口。对照组接在第 150 轮后，机间终止组接在第 125 轮后。每组重建 24 个合法车库开局，未恢复在飞场景和完整随机数状态。恢复后各 25 轮已核验，见[恢复记录](results/resume-proof-20261212.json)。

原始续训段保存在 `train/<组别>/segments/after_<恢复步数>/`。执行 `verify_training.py` 时，`resume_records.py` 只拼接旧段截至恢复点的有效前缀和新段，生成 `train/<组别>/verified/`，再按轮核对团队复位与 TensorBoard。不要直接拼接两段训练日志，旧段中检查点之后的数据已重新采集。

`contact_locations.py` 对每个地面首碰子步，在记录的相邻三维位置之间插值，估算球心下降到 10 cm 时的位置。输出 `evaluation/ground-contacts.csv` 每行对应一个首碰机体。统计团队数时按评估集、组别、交互数和种子去重。墙缝中线为 x = 8 m，终点要求 x > 10 m。

同一脚本按相对运动线段求两机中心距达到 20 cm 的首个根，写入 `evaluation/peer-contacts.csv`。其中 `midpoint_x_m` 是两机中心连线中点的纵向坐标。将两份接触记录复制到结果目录即可与 `episodes.csv` 联查。

## 并排录像

在前文设置的渲染环境中执行 `"$visfly_python" "$scripts/paired_replay.py" "$run"`。需要 FFmpeg、Pillow 和本机 ResearchFonts 目录中的 Noto Sans CJK SC 与 Arial。脚本使用与配对图相同的开发种子，复用基线的 Habitat 俯视相机，按原始位姿逐控制步回放。下方数字取截至该步三对飞机的最小三维中心距，包含子步间扫掠。两侧镜头各自缩放，结束的一侧停帧。案例为说明差异而选，不能代表总体成功率。
