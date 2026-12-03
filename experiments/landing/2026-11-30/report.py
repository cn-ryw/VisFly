"""Verify and summarize the training curve, holdout trials, and archived replays."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from paper_landing import ARCHIVE, CHECKPOINTS, EPOCHS, PROTOCOL, ROLLOUT, sha, write_json


def read_json(path):
    return json.loads(path.read_text())


def digitize(image_path, protocol):
    if sha(image_path) != protocol["figure7"]["sha256"]:
        raise ValueError(f"Unexpected Figure 7 image hash: {image_path}")
    image = np.asarray(Image.open(image_path).convert("RGB"))
    if image.shape != (825, 2100, 3):
        raise ValueError(f"Unexpected Figure 7 dimensions: {image.shape}")
    # Figure 7, right panel, red-orange Landing line. Sections hidden by
    # other curves are interpolated between visible columns.
    mask = np.all(image[27:519] == (255, 111, 60), axis=2)
    points = []
    for col in range(1270, 2043):
        drawn = np.flatnonzero(mask[:, col]) + 27
        if drawn.size:
            y = (drawn[0] + drawn[-1]) / 2
            steps = 10_000_000 * (col - 1269.5) / (2042.5 - 1269.5)
            points.append((steps, (519.5 - y) / (519.5 - 26.5), col, y))
    return np.asarray(points)


def window_mean(x, y, lo, hi):
    grid = np.r_[lo, x[(x > lo) & (x < hi)], hi]
    return float(np.trapz(np.interp(grid, x, y), grid) / (hi - lo))


def load_training(run, interrupted=False):
    train = run / "train"
    status = read_json(train / ("progress.json" if interrupted else "complete.json"))
    with (train / "training.csv").open() as f:
        rows = list(csv.DictReader(f))
    end = status["agent_steps"] if interrupted else CHECKPOINTS[-1]
    if interrupted:
        rows = [row for row in rows if int(row["agent_steps"]) <= end]
    x = np.array([int(row["agent_steps"]) for row in rows])
    expected = np.arange(ROLLOUT, end + 1, ROLLOUT)
    if not x.size or not np.array_equal(x, expected) or status["agent_steps"] != int(x[-1]):
        raise ValueError("Training records do not cover the formal budget exactly")
    if not np.array_equal([int(r["optimization_epochs"]) for r in rows],
                          expected // ROLLOUT * EPOCHS):
        raise ValueError("Recorded PPO optimization epochs disagree with rollout count")
    for steps in (n for n in CHECKPOINTS if n <= end):
        file = train / f"PPO_{steps}.zip"
        meta = read_json(file.with_suffix(".json"))
        if meta["agent_steps"] != steps or meta["sha256"] != sha(file):
            raise ValueError(f"Checkpoint {steps} does not match its manifest")
        with ZipFile(file) as zip_file:
            if zip_file.testzip() is not None:
                raise ValueError(f"ZIP integrity check failed for {file}")
    event_dirs = list(train.glob("PPO_paper_landing_*"))
    if len(event_dirs) != 1:
        raise ValueError(f"Expected one TensorBoard directory, found {event_dirs}")
    events = EventAccumulator(str(event_dirs[0]), size_guidance={"scalars": 0}).Reload()
    resume = read_json(train / "resume.json") if (train / "resume.json").exists() else None
    if resume:
        start = resume["start_agent_steps"]
        if not 0 < start <= end or start % ROLLOUT:
            raise ValueError("Invalid TensorBoard boundary for cold resume")
        prefix_events = EventAccumulator(str(train / "prefix-events"), size_guidance={"scalars": 0}).Reload()
    columns = []
    for key, tag in (("native_success_rate", "rollout/success_rate"), ("native_reward_mean", "rollout/ep_rew_mean")):
        values = np.array([float(row[key]) for row in rows])
        logged = events.Scalars(tag)
        if resume:
            logged = [event for event in prefix_events.Scalars(tag) if event.step <= start] + logged
        if interrupted:
            logged = [event for event in logged if event.step <= end]
        if not np.array_equal(x, [event.step for event in logged]):
            raise ValueError(f"TensorBoard timestep mismatch for {tag}")
        np.testing.assert_allclose(values, [event.value for event in logged], rtol=1e-6, atol=1e-7)
        columns.append(values)
    return status, rows, x, columns[0], columns[1]


def verify_evaluation(run, protocol, final_sha):
    root = run / "evaluation"
    complete = read_json(root / "complete.json")
    development = [root / "development" / f"PPO_{steps}" for steps in CHECKPOINTS]
    holdout = root / "holdout"
    summaries = [read_json(cohort / "summary.json") for cohort in development + [holdout]]
    reference = None
    for cohort, summary in zip(development + [holdout], summaries):
        seeds = (protocol["holdout_seeds_inclusive"] if cohort == holdout
                 else protocol["development_seeds_inclusive"])
        expected_count = seeds[1] - seeds[0] + 1
        if summary["seeds_inclusive"] != seeds or summary["episodes"] != expected_count:
            raise ValueError(f"Incomplete cohort: {cohort}")
        if summary["protocol_sha256"] != sha(PROTOCOL):
            raise ValueError(f"Cohort protocol hash mismatch: {cohort}")
        raw = [read_json(cohort / f"seed_{seed}.json") for seed in range(seeds[0], seeds[1] + 1)]
        initial = [row["initial_obs_sha256"] for row in raw]
        if cohort != holdout:
            if reference is not None and initial != reference:
                raise ValueError(f"Development starts diverged in {cohort}")
            reference = initial
        expected_sha = sha(run / "train" / summary["checkpoint"])
        if summary["checkpoint_sha256"] != expected_sha:
            raise ValueError(f"Cohort checkpoint hash mismatch: {cohort}")
        if sum(row["native_success"] for row in raw) != summary["native_successes"]:
            raise ValueError(f"Native success tally mismatch: {cohort}")
        if sum(row["low_speed_success"] for row in raw) != summary["low_speed_successes"]:
            raise ValueError(f"Low-speed success tally mismatch: {cohort}")
        for seed, row in zip(range(seeds[0], seeds[1] + 1), raw):
            if (row["seed"] != seed or row["checkpoint_sha256"] != expected_sha
                    or row["file_sha256"] != sha(cohort / f"seed_{seed}.npz")):
                raise ValueError(f"Trace hash or seed mismatch: {cohort}, seed {seed}")
    if (summaries[-1]["checkpoint_sha256"] != final_sha or complete["episodes"] != 500
            or not complete["development_initial_observations_match"]):
        raise ValueError("Final cohort or paired development checks did not match the protocol")
    return summaries


def make_plot(output, x, success, reward, points, windows, resume=None):
    font = "Noto Sans CJK JP"
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 11})
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 7.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(x / 1e6, 100 * success, color="#286879", lw=1.2, label="本机原版 PPO")
    axes[0].plot(points[:, 0] / 1e6, 100 * points[:, 1], color="#d85631", lw=1.8, label="论文图 7 估读")
    axes[0].set(ylabel="训练成功率（%）", ylim=(-3, 103))
    axes[0].legend(loc="lower right", frameon=False)
    axes[1].plot(x / 1e6, reward, lw=1.1, color="#33415b")
    axes[1].set(xlabel="累计智能体交互（百万步）", ylabel="本机回合回报", xlim=(0, 10.05))
    for item in windows:
        lo, hi = np.asarray(item["bounds"]) / 1e6
        for ax in axes:
            ax.axvspan(lo, hi, color="#5b8690", alpha=.12, zorder=0)
        axes[0].hlines(100 * item["cutoff"], lo, hi, colors="#6d483d", linestyles="dashed")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.25)
        if resume:
            ax.axvline(resume["start_agent_steps"] / 1e6, color="#747b86", lw=1.0, linestyle=":")
    if resume:
        axes[0].text(resume["start_agent_steps"] / 1e6 + .06, 101, "冷续训", va="top", color="#525860")
    fig.suptitle("VisFly 视觉降落 · 论文同期复现", x=.1, ha="left", fontsize=16)
    fig.tight_layout(rect=(.02, .02, .99, .94))
    fig.savefig(output, dpi=170)
    plt.close(fig)


def curve_windows(spec, points, x, success):
    windows = []
    for lo, hi in spec["figure7"]["windows"]:
        reference = window_mean(points[:, 0], points[:, 1], lo, hi)
        measured = window_mean(x, success, lo, hi) if x[0] <= lo and x[-1] >= hi else None
        cutoff = reference - spec["figure7"]["max_shortfall"]
        windows.append({
            "bounds": [lo, hi], "reference": reference, "measured": measured, "cutoff": cutoff,
            "passed": measured >= cutoff if measured is not None else None,
        })
    return windows


def archive_interruption(run, spec, points):
    train = run / "train"
    if not (train / "failure.json").is_file() or (train / "complete.json").exists():
        raise ValueError("Interrupted report requires a failed, incomplete training run")
    progress, rows, x, success, reward = load_training(run, interrupted=True)
    windows = curve_windows(spec, points, x, success)
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    make_plot(figures / "interrupted-vs-figure7.png", x, success, reward, points, windows)
    checkpoints = []
    registered = list(train.glob("PPO_*.json")) + list(train.glob("rolling_*.json"))
    for metadata in sorted(registered):
        path = metadata.with_suffix(".zip")
        info = read_json(metadata)
        if sha(path) != info["sha256"]:
            raise ValueError(f"Interrupted checkpoint hash mismatch: {path}")
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Interrupted checkpoint ZIP check failed: {path}")
        checkpoints.append(dict(info, file=path.name))
    newest = max(checkpoints, key=lambda v: v["agent_steps"])
    eval_record = run / "evaluation" / "interrupted.json"
    development = read_json(eval_record) if eval_record.exists() else None
    write_json(run / "interrupted-summary.json", {
        "training": progress, "verified_tensorboard_rows": len(rows), "figure7_windows": windows,
        "checkpoint": newest, "checkpoints": checkpoints, "development": development,
        "holdout": None, "passed": None,
    })
    print("Interrupted training verified through", x[-1], "interactions; newest checkpoint", newest["agent_steps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--interrupted", action="store_true", help="Verify completed training and checkpoint prefix")
    args = parser.parse_args()
    run, archive = args.run.resolve(), args.archive.resolve()
    if sha(run / "protocol.json") != sha(PROTOCOL):
        raise ValueError("Frozen protocol and repository protocol differ")
    spec = read_json(PROTOCOL)
    source_image = archive / "reference" / "train_curve.png"
    points = digitize(source_image, spec)
    if args.interrupted:
        archive_interruption(run, spec, points)
        return
    completed, rows, x, success, reward = load_training(run)
    resume_path = run / "train" / "resume.json"
    resume = read_json(resume_path) if resume_path.exists() else None
    cohorts = verify_evaluation(run, spec, completed["checkpoint_sha256"])
    holdout = cohorts[-1]
    windows = curve_windows(spec, points, x, success)
    curve_pass = all(item["passed"] for item in windows)
    holdout_pass = holdout["low_speed_successes"] >= spec["low_speed"]["min_holdout_successes"]
    figures = run / "figures"
    replay = read_json(figures / "holdout" / "replays.json")["cases"]
    expected_cases = {
        case: holdout[f"first_low_speed_{case}_seed"] for case in ("success", "failure")
        if holdout[f"first_low_speed_{case}_seed"] is not None
    }
    if {item["case"]: item["seed"] for item in replay} != expected_cases:
        raise ValueError("Replays do not match the predefined representative seeds")
    for item in replay:
        if sha(Path(item["video"])) != item["video_sha256"] or item["checkpoint_sha256"] != completed["checkpoint_sha256"]:
            raise ValueError(f"Replay manifest mismatch for {item['seed']}")
    make_plot(figures / "training-vs-figure7.png", x, success, reward, points, windows, resume)
    reference_dir = run / "reference"
    reference_dir.mkdir(exist_ok=True)
    shutil.copyfile(source_image, reference_dir / "train_curve.png")
    np.savetxt(reference_dir / "figure7-landing.csv", points, delimiter=",",
               header="agent_steps,plotted_success_rate,pixel_column,midline_row", comments="")
    summary = {
        "training": completed, "verified_tensorboard_rows": len(rows), "figure7_windows": windows,
        "curve_passed": curve_pass, "development": cohorts[:-1], "holdout": holdout,
        "holdout_passed": holdout_pass, "passed": curve_pass and holdout_pass, "replays": replay,
        "cold_resume": resume,
    }
    status = "达标" if summary["passed"] else "未达标"
    window_rows = "".join(
        f"| {w['bounds'][0]:,}–{w['bounds'][1]:,} | {w['reference']:.2%} | "
        f"{w['cutoff']:.2%} | {w['measured']:.2%} | {'通过' if w['passed'] else '未通过'} |\n"
        for w in windows
    )
    cohort_rows = "".join(
        f"| {'留出' if c['split'] == 'holdout' else '开发'} | {c['agent_steps']:,} | "
        f"{c['native_successes']}/{c['episodes']} | {c['low_speed_successes']}/{c['episodes']} |\n"
        for c in cohorts
    )
    native_speed = holdout["native_success_final_speed_m_s_quantiles_0_25_50_75_90_100"]
    speed_text = (f"原版成功回合的末速中位数为 {native_speed[2]:.3f} m/s，90 分位为 {native_speed[4]:.3f} m/s。"
                  if native_speed else "留出集中原版成功回合为 0。")
    video_lines = "".join(
        f"- [种子 {item['seed']} 的{'低速成功' if item['case'] == 'success' else '未达标'}回放]"
        f"(figures/holdout/{Path(item['video']).name})\n" for item in replay
    )
    training_mode = ""
    if resume:
        training_mode = (
            f"本次从 **{resume['start_agent_steps']:,} 步**的权重和 Adam 状态冷续训。"
            f"曲线在该处接合，原运行中其后的 {resume['discarded_steps']:,} 步保存在中断归档。"
            "续训重新创建仿真实例和随机流。 [续训记录](train/resume.json)\n\n"
        )
    report = f"""# VisFly 视觉降落论文同期复现

**联合验收{status}。** 正式训练完成 {completed['agent_steps']:,} 步，耗时 {completed['elapsed_s'] / 3600:.2f} 小时。论文曲线{'通过' if curve_pass else '未通过'}，留出试飞有 **{holdout['low_speed_successes']}/100** 个低速成功回合，门槛为 80/100。

## 训练曲线

| 交互步数窗口 | 论文估读 | 门槛 | 本机 | 判定 |
| --- | ---: | ---: | ---: | --- |
{window_rows}
{training_mode}
已逐点核对 {len(rows)} 条原版 PPO 日志和 TensorBoard。图 7 通过原图中降落曲线的可见像素估读，曲线交叠处做线性插值，区间边缘沿用最近可见值。原始论文日志及平滑设置未公开。 [本机对照图](figures/training-vs-figure7.png) · [图 7 原图](reference/train_curve.png)

## 独立试飞

| 起点集 | 检查点步数 | 原版成功 | 低速成功 |
| --- | ---: | ---: | ---: |
{cohort_rows}
低速判定取首次终止帧，要求目标中心横向和纵向偏差均小于 0.25 m，高度不超过 0.15 m，且三维速度不超过 0.3 m/s。{speed_text}留出集共有 {holdout['native_successes_with_collision']} 个原版成功回合同时报告碰撞标志。 [留出逐回合数据](evaluation/holdout/episodes.csv)

{video_lines}
## 运行记录

本次使用一个训练种子、一个车库和同一分布的独立起点。同期数据集全局注册表对其他场景的缺失资产发出警告。选中的降落车库成功加载，短跑与正式训练均使用同一历史资产和绑定。原版图像分割在空掩膜时沿用上一帧中心。 [来源与文件指纹](train/provenance.json) · [生效参数](train/effective.json) · [协议](protocol.json)

[最终权重](train/{completed['checkpoint']}) · [权重校验信息](train/{Path(completed['checkpoint']).stem}.json) · [完整数字结果](summary.json)
"""
    (run / "REPORT.md").write_text(report)
    write_json(run / "summary.json", summary)
    print("Curve pass:", curve_pass, "holdout pass:", holdout_pass, "overall pass:", summary["passed"])


if __name__ == "__main__":
    main()
