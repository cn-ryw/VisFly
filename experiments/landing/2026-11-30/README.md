# VisFly 视觉降落论文同期复现

本实验复用已核验的穿缝同期运行环境，从头运行作者的 `examples/landing/rl.py`。正式训练固定种子 0，48 架并行，累计 10,002,432 个智能体交互。验收要求图 7 的两个训练窗口均达标，且最终模型在 100 个留出起点中至少完成 80 次低速降落。 [论文 IV-C](https://arxiv.org/html/2407.14783v4#S4.SS3) · [冻结协议](protocol.json)

## 运行

在仓库根目录使用新的运行目录。历史源码、资产、渲染器和图 7 原始 PNG 来自前一次 `crossing` 的归档。 [运行环境来源](../../crossing/2026-11-23/README.md)

```bash
scripts="$PWD/experiments/landing/2026-11-30"
archive=/absolute/path/to/paper-crossing-20261123
python_bin=python
run=/absolute/path/to/new-landing-run

export PYTHONPATH="$archive/setup/renderer-lib"
export VISFLY_ARCHIVE="$archive"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"$python_bin" "$scripts/train.py" "$run/smoke" --smoke --archive "$archive"
"$python_bin" "$scripts/evaluate.py" "$run" --smoke --archive "$archive"
"$python_bin" "$scripts/replay.py" "$run" --smoke --archive "$archive"
"$python_bin" -m unittest discover -s "$scripts" -p 'test_*.py' -v
systemd-inhibit --what=idle:sleep --mode=block --who="VisFly landing" \
    --why="Keep the training and evaluation GPU contexts active" \
    bash "$scripts/run_pipeline.sh" "$run" "$archive"
```

正式运行由 `run_pipeline.sh` 依次执行训练、评估、回放和报告。中断评估可重新运行 `evaluate.py`，它会按文件和权重哈希复用已完成的回合。训练的滚动检查点含权重和优化器状态。由它们重开时会重新构造仿真实例和采样状态，须将结果作为单独的训练段记录。

如果正式训练中断，`report.py --interrupted` 会单独核对并归档已完成的训练记录。运行时恢复后可用 `evaluate.py --interrupted` 和 `replay.py --interrupted` 评估已保存的开发集检查点并生成回放。

## 检查点续训

先对首次中断的实验运行 `report.py --interrupted`，再在新的目录续训。入口核对归档的哈希、已完成轮次和 Adam 步数，并保留相同的总步数预算。

```bash
systemd-inhibit --what=idle:sleep --mode=block --who="VisFly landing" \
    --why="Keep the training and evaluation GPU contexts active" \
    bash "$scripts/run_pipeline.sh" "$new_run" "$archive" --resume-from "$interrupted_run"
```

续训目录中的 `train/resume.json` 记录恢复点、原运行出处和重新初始化条件。最终报告会用竖线标出训练曲线的续训边界。

## 结果位置

本机运行根目录为 paper-landing-20261130（归档 `paper-landing-20261130`）。训练状态写入 `train/progress.json`。全流程结束后，`REPORT.md` 有验收结果和证据链接。原始观测轨迹、权重、视频和截图均保存在运行目录中。

## 接地停稳对照

两组各跑满 10,002,432 步。原版组使用前述入口。改进组在同一车库加入四个虚拟着地点，俯仰和滚转通过机体姿态参与接触计算。支撑使用零恢复系数和 0.6 的摩擦系数。仿真使用标记区内实测垫面高度 2.4 mm 和垫外地板高度 0 mm。 [接地协议](contact_protocol.json)

不同实验目录中的 `experiment.json` 标出奖励版本、种子和步数。`terminal` 沿用原版过程奖励并替换终点奖励。`shaped` 每步还计算横向误差变化、下降速度跟踪和倾角。奖励过程在仿真中用位置状态计算，策略读取原版 RGB、飞行状态和图像目标中心。

```bash
root=/absolute/path/to/contact-study
# 用原版命令启动 "$root/original"，并为服务记录对应的 systemd 用户单元名。
"$python_bin" "$scripts/contact_experiment.py" --archive "$archive" preflight "$root/preflight"
"$python_bin" "$scripts/contact_pipeline.py" "$root" --archive "$archive" --original-unit "$original_unit"
"$python_bin" "$scripts/live_progress.py" "$root" --archive "$archive" --contact-experiment --port 6008
```

完整原版结束后，流程依次运行两套奖励短跑及其开发集试飞。在需要示范初始化时，从独立的仿真种子收集参考控制轨迹。固定方案后运行第二个种子的短程复核，以及改进组完整训练。最后在同一接触环境和同一留出起点上评估两组权重。阶段写入 `stage.json`，最终报告链接到 `comparison/paired.csv`、各组检查点和回放。

## 纠偏示范复训

`corrective_imitation.py` 使用已经冻结的成功示范语料，从历史网络构造模型，再按 `imitation_protocol.json` 采集和更新八轮。`--archived-initialization` 复用种子 0 的原始行为克隆权重，用于核对归档结果。省略该选项会从给定种子重新做行为克隆初始化。

```bash
history=/absolute/path/to/landing-contact-20261202
study=/absolute/path/to/followup-run
"$python_bin" "$scripts/corrective_imitation.py" train "$study/near-pad-seed1" --history "$history" --seed 1
"$python_bin" "$scripts/corrective_imitation.py" evaluate-run "$study/near-pad-seed1" "$study/near-pad-seed1/evaluation"
"$python_bin" "$scripts/training_success.py" "$study/near-pad-seed1/training-episodes.csv" \
    "$study/near-pad-seed1/rounds.json" "$study/near-pad-seed1/training-success.png" "$study/near-pad-seed1/training-success.csv"
```

训练成功率取最近 100 个结束的采样回合，图中标记参考动作的混合比例。独立试飞使用 `development-curve.csv` 和开发集、留出集各自的 `summary.json`。`evaluate-run --final-only` 用于只检查消融组的最终权重。

移动垫位由 `landing_layouts.py` 生成新场景配置，输出 `layout.json` 和参考控制器的物理预检。现有权重可通过 `corrective_imitation.py evaluate ... --layout LAYOUT.json --seeds FIRST LAST` 试飞。 [下一阶段计划](../../../docs/plans/2026-12-03-landing-next-experiments.md)

## 实时仿真

使用冻结的最终权重运行 13 个留出起点，包括原始车库、左右移垫和公寓。窗口需要 Tk 和桌面会话。完成的实验目录应包含 `formal-protocol/` 和 `residual-formal/seed-0/`。

```bash
archive=/absolute/path/to/paper-crossing-20261123
study=/absolute/path/to/landing-relative-20261203
export PYTHONPATH="$archive/setup/renderer-lib"
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet PYTHONDONTWRITEBYTECODE=1
python experiments/landing/2026-11-30/landing_viewer.py --archive "$archive" --study-dir "$study"
```

场景和起点可从顶部下拉框切换。空格暂停或继续，左右箭头切换，R 重飞，Esc 关闭。在同一命令末尾加 `--check` 可无窗口核对全部起点的结局。 [实验归档和文件指纹](../../../docs/experiments/landing/2026-12-03/CLOSEOUT.md)
