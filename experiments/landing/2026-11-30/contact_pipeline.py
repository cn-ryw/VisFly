"""Sequence the original replication, contact trials, and paired final evaluation."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from contact_experiment import ORIGINAL, PROTOCOL
from contact_landing import VARIANTS
from paper_landing import ARCHIVE, BUDGET, load_example, sha, write_json
from replay import render_case


def read(path):
    return json.loads(path.read_text())


def checkpoint(folder):
    data = read(folder / "complete.json")
    path = folder / data["checkpoint"]
    if sha(path) != data["checkpoint_sha256"]:
        raise ValueError(f"Frozen checkpoint differs from completion record: {path}")
    return path


def add_plot(root):
    with (root / "improved/train/training.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    x = np.asarray([int(row["agent_steps"]) for row in rows]) / 1e6
    y = np.asarray([float(row["native_success_rate"]) for row in rows]) * 100
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(x, y, color="#147359", lw=1.1)
    ax.set(xlabel="累计智能体交互（百万步）", ylabel="最近 100 回合停稳成功率（%）", ylim=(-2, 102))
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(root / "figures/improved-training.png", dpi=150)
    plt.close(fig)


def compare(root, archive, protocol, selected):
    original = read(root / "original/summary.json")
    evaluation = root / "comparison"
    keys = ("original", "improved")
    measures = {key: read(evaluation / key / "summary.json") for key in keys}
    first, last = protocol["holdout_seeds_inclusive"]
    seeds = range(first, last + 1)
    paired = []
    for seed in seeds:
        runs = [read(evaluation / key / f"seed_{seed}.json") for key in keys]
        if (runs[0]["initial_obs_sha256"] != runs[1]["initial_obs_sha256"]
                or runs[0]["start_outside"] != runs[1]["start_outside"]):
            raise ValueError(f"Initial observations differ in paired test {seed}")
        for key, row in zip(keys, runs):
            path = evaluation / key / f"seed_{seed}.npz"
            if sha(path) != row["file_sha256"] or row["checkpoint_sha256"] != measures[key]["checkpoint_sha256"]:
                raise ValueError(f"Paired episode hash mismatch: {path}")
        paired.append({
            "seed": seed, "start_outside": runs[0]["start_outside"],
            "original_settled": runs[0]["contact_success"], "improved_settled": runs[1]["contact_success"],
            "original_outcome": runs[0]["outcome"], "improved_outcome": runs[1]["outcome"],
        })
    with (evaluation / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    for key in keys:
        if sum(row[f"{key}_settled"] for row in paired) != measures[key]["settled"]:
            raise ValueError(f"Inconsistent paired success tally for {key}")
    result = measures["improved"]
    acceptance = (result["settled"] >= protocol["holdout_min_settled"]
                  and result["outside_settled"] / result["outside_episodes"] >= protocol["holdout_min_outside_rate"])

    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    add_plot(root)
    rl, _ = load_example(archive)
    videos = []
    for key in keys:
        for case in ("success", "failure"):
            seed = measures[key][f"first_{case}_seed"]
            if seed is not None:
                videos.append(render_case(rl, evaluation / key, figures, f"{key}-{case}", seed))
    write_json(figures / "replays.json", {"cases": videos})
    write_json(root / "results.json", {
        "paper_curve_passed": original["curve_passed"], "paper_windows": original["figure7_windows"],
        "contact_accepted": acceptance, "selected": selected, "evaluations": measures,
        "paired_trials": len(paired), "replays": videos,
    })
    table = ""
    for key, title in (("original", "原版"), ("improved", "改进")):
        row = measures[key]
        speed = "—" if row["median_contact_speed_m_s"] is None else f"{row['median_contact_speed_m_s']:.3f} m/s"
        table += (f"| {title} | {row['position_gate_reaches']}/100 | {row['settled']}/100 | "
                  f"{row['outside_settled']}/{row['outside_episodes']} | {speed} |\n")
    media = " · ".join(f"[{item['case']}](figures/{Path(item['video']).name})" for item in videos)
    title = "达标" if acceptance else "未达标"
    original_title = "通过" if original["curve_passed"] else "未通过"
    (root / "REPORT.md").write_text(f"""# VisFly 视觉降落复现与接地停稳

原版训练曲线对照**{original_title}**，改进组的接地停稳验收**{title}**。两组各完成一次完整 1000 万步训练，第二个训练种子用于短程复核。 [原版曲线报告](original/REPORT.md) · [改进组曲线](figures/improved-training.png) · [奖励筛选记录](selection.json)

## 同口径接地试飞

| 组别 | 达到原位置高度门槛 | 接地停稳 | 垫外起点停稳 | 首次接触速度中位数 |
| --- | ---: | ---: | ---: | ---: |
{table}
同一批起点的初始观测已逐个核对。接地使用四个虚拟着地点、零恢复系数和 0.6 的摩擦系数。首次接触前速度取接触响应施加前的值。改进组的门槛为 80/100 且垫外起点至少 80%。图 7 的数值来自原版训练口径，接地停稳使用上表共同评估口径。 [配对试飞](comparison/paired.csv) · [原版明细](comparison/original/episodes.csv) · [改进明细](comparison/improved/episodes.csv)

{media}

[完整结果](results.json) · [接触预检](preflight/complete.json) · [冻结协议](contact_protocol.json)
""")


class Pipeline:
    def __init__(self, root, archive, original_unit):
        self.root = root
        self.archive = archive
        self.original_unit = original_unit
        self.protocol = read(PROTOCOL)
        self.script = Path(__file__).resolve().with_name("contact_experiment.py")

    def phase(self, name, run=None):
        write_json(self.root / "stage.json", {
            "stage": name, "active_training": None if run is None else str(run.relative_to(self.root)),
        })
        print(name, flush=True)

    def call(self, log, *args):
        target = self.root / "logs" / f"{log}.log"
        with target.open("a") as output:
            subprocess.run([sys.executable, "-u", str(self.script), "--archive", str(self.archive),
                            *map(str, args)], stdout=output, stderr=subprocess.STDOUT, check=True)

    def wait_for_original(self):
        original = self.root / "original"
        exit_marker = original / "pipeline.exit"
        self.phase("original", original / "train")
        while not exit_marker.exists():
            service = subprocess.run(["systemctl", "--user", "is-active", "--quiet", self.original_unit])
            if service.returncode and not exit_marker.exists():
                raise RuntimeError(f"{self.original_unit} stopped before recording an exit status")
            time.sleep(15)
        if exit_marker.read_text().strip() != "0":
            raise RuntimeError(f"Original experiment failed (see {original})")

    def train(self, folder, variant, seed, budget, demo=None):
        self.phase(folder, self.root / folder / "train")
        out = self.root / folder / "train"
        options = ["--variant", variant, "--seed", seed, "--budget", budget]
        if demo is not None:
            options += ["--demo", demo]
        self.call(folder, "train", out, *options)
        return checkpoint(out)

    def evaluate_pilot(self, folder, variant, seed, demo=None):
        path = self.train(folder, variant, seed, self.protocol["pilot_budget"], demo)
        output = self.root / folder / "development"
        self.phase(f"{folder}_evaluation")
        self.call(f"{folder}-evaluation", "evaluate", output, path, "--split", "development")
        return {
            "name": folder, "variant": variant, "seed": seed,
            "demo": str(demo) if demo else None, "evaluation": read(output / "summary.json"),
            "thrust_floor_recent": read(path.parent / "contact-progress.json")["minimum_thrust_share_last_10000"],
        }

    def run(self):
        if sha(self.root / "contact_protocol.json") != sha(PROTOCOL):
            raise ValueError("Frozen contact protocol differs")
        if not (self.root / "preflight/complete.json").exists():
            self.phase("preflight")
            self.call("preflight", "preflight", self.root / "preflight")
        self.wait_for_original()
        seed = self.protocol["training_seed"]
        check_seed = self.protocol["check_seed"]
        candidates = [self.evaluate_pilot(f"pilot_{variant}", variant, seed) for variant in VARIANTS]
        eligible = [row for row in candidates
                    if row["evaluation"]["outside_settled"] > 0 and row["thrust_floor_recent"] < .9]
        if not eligible:
            self.phase("demonstrations")
            output = self.root / "demonstrations"
            self.call("demos", "demos", output)
            demo = output / "demonstrations.npz"
            if sha(demo) != read(output / "complete.json")["sha256"]:
                raise ValueError("Demonstration digest mismatch")
            fallback = self.evaluate_pilot("pilot_demonstration", "shaped", seed, demo)
            candidates.append(fallback)
            # When the PPO-only trials fail screening, carry the tested fallback forward.
            eligible = [fallback]

        def rank(row):
            evaluation = row["evaluation"]
            speed = evaluation["median_contact_speed_m_s"]
            return (evaluation["outside_settled"], evaluation["settled"],
                    -speed if speed is not None else -float("inf"))

        selected = max(eligible, key=rank)
        demo = Path(selected["demo"]) if selected["demo"] else None
        checks = [
            self.evaluate_pilot("seed1_original", ORIGINAL, check_seed),
            self.evaluate_pilot("seed1_improved", selected["variant"], check_seed, demo),
        ]
        write_json(self.root / "selection.json", {"candidates": candidates, "selected": selected, "seed_check": checks})
        if self.protocol["full_budget"] != BUDGET:
            raise ValueError("Full budget does not match the written protocol")
        improved = self.train("improved", selected["variant"], seed, BUDGET, demo)
        self.phase("comparison")
        for key, path in (("original", checkpoint(self.root / "original/train")), ("improved", improved)):
            self.call(f"comparison-{key}", "evaluate", self.root / "comparison" / key,
                      path, "--split", "holdout")
        self.phase("report")
        compare(self.root, self.archive, self.protocol, selected)
        self.phase("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--original-unit", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "logs").mkdir()
    shutil.copyfile(PROTOCOL, root / "contact_protocol.json")
    pipeline = Pipeline(root, args.archive.resolve(), args.original_unit)
    try:
        pipeline.run()
    except BaseException:
        write_json(root / "pipeline-failure.json", {"traceback": traceback.format_exc()})
        pipeline.phase("failed")
        raise


if __name__ == "__main__":
    main()
