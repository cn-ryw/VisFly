"""Check the completed landing study and publish its result and artifact index."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from compare_learning_curves import RULES, fixed_start_curves, training_curves
from paper_landing import ARCHIVE, PROTOCOL, load_example, sha, write_json
from replay import render_case
from report import window_mean
from residual_score import FIXED_DESCENT_SCALE, verified_ppo_checkpoint
from residual_study_report import (FINAL_STEPS, audit_development, audit_evaluation, audit_training,
                                  paired_difference)
from residual_validation import load_scored_episodes, read, summarize


LABELS = {"native": "原版原垫", "nominal": "严格停稳原垫", "left-35cm": "左移 35 厘米",
          "right-35cm": "右移 35 厘米", "apartment": "公寓"}


def csv_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def audit_curves(run, protocol_path, controls, terminal_development, steps):
    root = run / "evaluation" / "paired-learning-curves"
    index = read(root / "summary.json")
    recorded_through = index["learned_training_steps"]
    if not steps <= recorded_through <= FINAL_STEPS or index["protocol_sha256"] != sha(protocol_path):
        raise ValueError("Curve publication uses a different budget or protocol")
    training, through = training_curves(run, controls)
    if recorded_through > through or index["training_rules"] != RULES:
        raise ValueError("Curve publication differs from the recorded training rules")
    actual = [(row["method"], int(row["policy_interactions"]), float(row["success_rate_last_100"]), row["criterion"])
              for row in csv_rows(root / "training-success.csv")]
    expected = [(method, step, rate, RULES[method]) for method, series in training.items() for step, rate in series
                if method != "learned" or step <= recorded_through]
    if actual != expected:
        raise ValueError("Exported training curve differs from the recorded training rounds")
    fixed = fixed_start_curves(run, root, terminal_development, read(protocol_path), controls)
    actual_fixed = csv_rows(root / "fixed-start-success.csv")
    if index["fixed_start_checkpoints"] != fixed or actual_fixed != [{k: str(v) for k, v in row.items()} for row in fixed]:
        raise ValueError("Exported checkpoint curve differs from the paired episode records")
    for name in ("training-success.png", "fixed-start-success.png"):
        with Image.open(root / name) as picture:
            picture.verify()
    return root


def control_rows(shards, settings, digest, runtime, mode, layout, controller, budget):
    for shard in shards:
        manifest = read(shard / "manifest.json")
        expected = (runtime, mode, layout, controller, budget, digest)
        actual = (manifest["runtime"], manifest["mode"], manifest["layout"], manifest["controller"],
                  manifest["policy_interactions"], manifest.get("checkpoint_sha256"))
        if expected != actual:
            raise ValueError(f"Counterpart trial differs from its frozen comparison: {shard}")
    return load_scored_episodes(shards, digest, settings["seeds"])


def audit_controls(run, protocol, report, cases, controls):
    root = run / "final-report"
    paired_csv = []
    for name, path in (("original", controls["original"]), ("demonstration", controls["improved"])):
        _, digest = verified_ppo_checkpoint(path, FINAL_STEPS)
        for group in ("native", "nominal"):
            native = group == "native"
            settings = protocol["holdout"][group]
            shard_root = root / "controls" / name / group
            shards = sorted(folder for folder in shard_root.iterdir() if folder.is_dir())
            rows = control_rows(shards, settings, digest, protocol["runtime"], "native" if native else "contact",
                                {}, "ppo", FINAL_STEPS)
            evaluated = summarize(rows, native, settings)
            difference = paired_difference(cases[group], rows, native)
            expected = {**evaluated, **difference, "policy_interactions": FINAL_STEPS, "checkpoint_sha256": digest}
            if report["ppo_controls"][name][group] != expected:
                raise ValueError(f"PPO comparison report differs from individual trials: {shard_root}")
            key = "native_success" if native else "contact_success"
            paired_csv.extend({"control": name, "condition": group, "seed": str(a["seed"]),
                               "residual_success": str(a[key]), "control_success": str(b[key])}
                              for a, b in zip(cases[group], rows))
    if paired_csv != csv_rows(root / "paired-controls.csv"):
        raise ValueError("Exported learned/PPO episode pairs differ from their case records")

    fixed_root = run / "evaluation" / "fixed-braking" / "holdout" / str(FINAL_STEPS)
    fixed = read(fixed_root / "summary.json")
    if (fixed["fixed_braking_training_interactions"] != 0 or fixed["fixed_braking_descent_scale"] != FIXED_DESCENT_SCALE
            or fixed["learned_checkpoint_sha256"] != report["training"]["checkpoints"][-1]["sha256"]
            or fixed["learned_policy_interactions"] != FINAL_STEPS or fixed["groups"].keys() != cases.keys()):
        raise ValueError("Fixed visual braking publication differs from the formal comparison")
    for group, evaluation in fixed["groups"].items():
        native = group == "native"
        layout = read(Path(protocol["layouts"][group]["layout"])) if group in protocol["layouts"] else {}
        settings = protocol["holdout"][group]
        shards = list(map(Path, evaluation["fixed_shards"]))
        rows = control_rows(shards, settings, None, protocol["runtime"], "native" if native else "contact",
                            layout, "fixed_visual_braking", 0)
        if (evaluation["fixed_braking"] != summarize(rows, native, settings)
                or evaluation["learned"] != report["holdout"][group]
                or evaluation["paired"] != paired_difference(cases[group], rows, native)):
            raise ValueError(f"Fixed braking report differs from individual trials: {group}")
    return fixed, fixed_root / "summary.json"


def audit_replays(run, protocol, archive, digest):
    figures = run / "figures"
    paths = read(run / "evaluation" / "holdout" / str(FINAL_STEPS) / "summary.json")["groups"]
    cases = read(figures / "replays.json")["cases"]
    retained = {}
    for group, item in paths.items():
        if group == "native":
            continue
        for shard in map(Path, item["shards"]):
            for trace in sorted(shard.glob("seed_*.npz")):
                row = read(trace.with_suffix(".json"))
                retained[group, row["seed"]] = (shard, row)
    rl = None
    for label, success in (("success", True), ("failure", False)):
        if any(case["case"].endswith(f"-{label}") for case in cases):
            continue
        example = next((key for key, (_, row) in retained.items() if row["contact_success"] == success), None)
        if example is not None:
            group, seed = example
            directory, _ = retained[example]
            layout = read(Path(protocol["layouts"][group]["layout"])) if group in protocol["layouts"] else None
            if rl is None:
                rl, runtime = load_example(archive)
                if runtime != protocol["runtime"]:
                    raise ValueError("Replay simulator differs from the frozen holdout runtime")
            cases.append(render_case(rl, directory, figures, f"{group}-{label}", seed, layout=layout))
    for case in cases:
        group, label = case["case"].rsplit("-", 1)
        _, row = retained[group, case["seed"]]
        if (row["file_sha256"] != case["trace_sha256"] or row["checkpoint_sha256"] != digest
                or case["checkpoint_sha256"] != digest or sha(Path(case["video"])) != case["video_sha256"]
                or row["contact_success"] != (label == "success")):
            raise ValueError(f"Replay differs from its holdout trace: {case['case']}")
    return cases


def link(name, path):
    return f"[{name}](<{path}>)"


def write_delivery(run, protocol_path, report, fixed, fixed_path, curves, replays, paper):
    output = run / "final-report"
    audit = report["training"]
    seconds = int(audit["training_elapsed_s"])
    qualified = sum(group["passed"] for group in report["holdout"].values())
    lines = ["# VisFly 降落的千万步结果", "",
             f"训练种子 {audit['training_seed']} 完成 **{FINAL_STEPS:,} 步**，共 {audit['verified_blocks']} 批、"
             f"{audit['optimizer_updates']:,} 次更新，耗时 {seconds // 3600} 小时 {(seconds // 60) % 60} 分钟。"
             f"{audit['demonstration_interactions']:,} 步参考示范单独记账，策略采样混入参考动作 {audit['reference_action_steps']} 步。",
             "", f"学习权重通过 **{qualified}/{len(report['holdout'])}** 项预先冻结的留出门槛。",
             "", "| 留出条件 | 学习权重 | 单侧 95% 下界 | 垫外成功 | 固定制动 | 学习／固定触地 P95（m/s） |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group, trained in report["holdout"].items():
        baseline = fixed["groups"][group]["fixed_braking"]
        p95 = " / ".join(f"{row['p95_first_contact_speed_m_s']:.3f}" if "p95_first_contact_speed_m_s" in row else "—"
                         for row in (trained, baseline))
        lines.append(f"| {LABELS[group]} | {trained['successes']}/{trained['episodes']} | "
                     f"{trained['one_sided_95_percent_lower']:.2%} | {trained['outside_successes']}/{trained['outside_starts']} | "
                     f"{baseline['successes']}/{baseline['episodes']} | {p95} |")
    lines += ["", "| 同预算 PPO 对照 | 原版原垫 | 严格停稳原垫 |", "| --- | ---: | ---: |"]
    for name, title in (("original", "原版 PPO"), ("demonstration", "示范初始化后继续 PPO")):
        native, contact = [report["ppo_controls"][name][group] for group in ("native", "nominal")]
        lines.append(f"| {title} | {native['successes']}/{native['episodes']} | {contact['successes']}/{contact['episodes']} |")
    lines += ["", f"论文图 7 在 900–1,000 万步的原版训练成功率估读为 **{paper['estimated_rate']:.2%}**。"
              "上表记录本机冻结权重的独立试飞结果。 [论文图 7](https://arxiv.org/html/2407.14783v4#S4.SS3)",
              "", "## 数据、图和回放", "",
              "- " + " · ".join([link("正式核验与接地指标", output / "summary.json"), link("固定制动配对", fixed_path),
                                     link("PPO 逐起点配对", output / "paired-controls.csv"), link("冻结评估协议", protocol_path)]),
              "- " + " · ".join([link("训练成功率图", curves / "training-success.png"),
                                     link("固定起点评估图", curves / "fixed-start-success.png"),
                                     link("逐训练批次", curves / "training-success.csv"),
                                     link("试飞曲线数据", curves / "fixed-start-success.csv")]),
              "- " + link("最终权重", audit["checkpoints"][-1]["path"])]
    for case in replays:
        group, label = case["case"].rsplit("-", 1)
        outcome = "成功" if label == "success" else "失败"
        name = f"{LABELS[group]}{outcome}回放（起点 {case['seed']}）"
        lines.append("- " + link(name, case["video"]))
    path = output / "FINAL.md"
    temp = path.with_suffix(".partial")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(path)
    assets = [output / "summary.json", output / "paired-controls.csv", fixed_path, protocol_path,
              *(curves / name for name in ("training-success.png", "training-success.csv",
                                           "fixed-start-success.png", "fixed-start-success.csv"))]
    write_json(output / "delivery.json", {"accepted": report["holdout_accepted"], "formal_steps": FINAL_STEPS,
               "validation_protocol_sha256": sha(protocol_path), "checkpoint": audit["checkpoints"][-1],
               "paper_figure_7": paper, "replays": replays, "fixed_braking_comparison": str(fixed_path),
               "artifacts": {str(asset): sha(asset) for asset in assets}, "report": str(path), "report_sha256": sha(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("training_code", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("improved", type=Path)
    parser.add_argument("terminal_development", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--frozen-protocol-sha256", required=True)
    args = parser.parse_args()
    run, protocol_path = args.run.resolve(), args.protocol.resolve()
    if sha(protocol_path) != args.frozen_protocol_sha256:
        raise ValueError("Validation protocol differs from the pre-training fingerprint")
    controls = {"original": args.original.resolve(), "improved": args.improved.resolve()}
    protocol = read(protocol_path)
    report = read(run / "final-report" / "summary.json")
    audit = audit_training(run, args.training_code.resolve(), FINAL_STEPS)
    development, _ = audit_development(run, protocol, audit["checkpoints"])
    holdout, cases = audit_evaluation(run, protocol, "holdout", audit["checkpoints"][-1])
    if (report["training"] != audit or report["holdout"] != holdout
            or report["development"] != {str(step): value for step, value in development.items()}
            or report["validation_protocol_sha256"] != sha(protocol_path)
            or report["holdout_accepted"] != all(row["passed"] for row in holdout.values())):
        raise ValueError("Formal summary disagrees with the training and evaluation records")
    fixed, fixed_path = audit_controls(run, protocol, report, cases, controls)
    curves = audit_curves(run, protocol_path, controls, args.terminal_development.resolve(), FINAL_STEPS)
    replays = audit_replays(run, protocol, args.archive.resolve(), audit["checkpoints"][-1]["sha256"])
    figure = controls["original"].parent / "reference" / "train_curve.png"
    if sha(figure) != read(PROTOCOL)["figure7"]["sha256"]:
        raise ValueError("Recorded paper figure differs from the archived source")
    source = figure.with_name("figure7-landing.csv")
    points = np.loadtxt(source, delimiter=",", skiprows=1)
    paper = {"steps": [9_000_000, 10_000_000], "estimated_rate": window_mean(points[:, 0], points[:, 1], 9_000_000, 10_000_000),
             "image_sha256": sha(figure), "digitized_csv_sha256": sha(source)}
    write_delivery(run, protocol_path, report, fixed, fixed_path, curves, replays, paper)


if __name__ == "__main__":
    main()
