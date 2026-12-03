"""Audit the formal landing budget and compare final weights on paired held-out starts."""
import argparse
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest
import torch

from paper_landing import AGENTS, ARCHIVE, ROLLOUT, STEPS, sha, write_json
from residual_score import verified_ppo_checkpoint
from residual_validation import load_scored_episodes, read, run_score_jobs, summarize
from train_residual import FORMAL_CHECKPOINTS


FINAL_STEPS = FORMAL_CHECKPOINTS[-1]


def verify_checkpoint(run, state_path, record):
    steps = record["policy_interactions"]
    path = run / "checkpoints" / f"steps_{steps:08d}.pt"
    meta = read(path.with_suffix(".json"))
    counters = ("block", "training_seed", "policy_interactions", "optimizer_updates")
    if (any(meta[key] != record[key] for key in counters) or meta["training_state_sha256"] != record["state_sha256"]
            or sha(path) != meta["checkpoint_sha256"]):
        raise ValueError(f"Published checkpoint differs from its training state: {path}")
    actor = torch.load(path, map_location="cpu", weights_only=True)
    trained = torch.load(state_path, map_location="cpu", weights_only=True)["actor"]
    if actor.keys() != trained.keys() or any(not torch.equal(tensor, trained[key]) for key, tensor in actor.items()):
        raise ValueError(f"Published network tensors differ from the optimizer snapshot: {path}")
    return {"steps": steps, "path": str(path), "sha256": meta["checkpoint_sha256"]}


def audit_training(run, training_code, through):
    manifest = read(run / "manifest.json")
    if (manifest["pilot"] or manifest["agents"] != AGENTS or manifest["control_steps_per_block"] != STEPS
            or manifest["target_policy_interactions"] != FINAL_STEPS or manifest["reference_actions_mixed"]):
        raise ValueError("Training manifest differs from the formal interaction budget")
    source_hashes = {**manifest["guidance_sources"], "train_residual.py": manifest["training_source_sha256"]}
    for name, digest in source_hashes.items():
        if sha(training_code / name) != digest:
            raise ValueError(f"Training source fingerprint mismatch: {name}")
    demos = Path(manifest["demonstrations"])
    demonstration = read(demos / "manifest.json")
    if (sha(demos / "samples.npz") != manifest["demonstrations_sha256"]
            or demonstration["actual_reference_interactions"] != manifest["reference_interactions"]):
        raise ValueError("The separate demonstration corpus differs from the training manifest")
    progress = read(run / "progress.json")
    if through > progress["policy_interactions"] or through not in FORMAL_CHECKPOINTS[1:]:
        raise ValueError("Training has not reached the requested frozen checkpoint")

    journal = run / "journal"
    end = through // ROLLOUT
    outcomes, window = Counter(), Counter()
    corrected = labeled = 0
    speeds = []
    checkpoints = []
    for block in range(end + 1):
        directory = journal / f"{block:04d}"
        record = read(directory / "record.json")
        steps = ROLLOUT * block
        seed = manifest["training_seed"]
        updates = manifest["warm_updates"] + block * manifest["block_updates"]
        if (record["block"], record["policy_interactions"], record["training_seed"], record["optimizer_updates"]) != (
                block, steps, seed, updates):
            raise ValueError(f"Rollout counters disagree at {directory}")
        state_path = directory / "optimizer-and-actor.pt"
        if sha(state_path) != record["state_sha256"]:
            raise ValueError(f"Rollout state fingerprint mismatch: {state_path}")
        if block:
            if (record["reset_seed"], record["layout_index"]) != (
                    100_000 + seed * 10_000 + block, block % len(manifest["layouts"])):
                raise ValueError(f"Rollout uses a different seed or layout: {directory}")
            labels_path = directory / "labels.npz"
            if sha(labels_path) != record["labels_sha256"]:
                raise ValueError(f"Rollout labels fingerprint mismatch: {labels_path}")
            count = record["labeled_active_steps"]
            with np.load(labels_path) as data:
                if data["features"].shape != (count, 16) or data["labels"].shape != (count,):
                    raise ValueError(f"Rollout label count differs from its record: {directory}")
            episodes = record["episodes"]
            tally = Counter(row["outcome"] for row in episodes)
            if tally != record["counts"] or any(
                row["teacher_share"] != 0. or not steps - ROLLOUT < row["agent_steps"] <= steps for row in episodes
            ):
                raise ValueError(f"Episode tally or action-source ledger differs: {directory}")
            outcomes.update(tally)
            window.update(row["outcome"] for row in episodes if 9_000_000 < row["agent_steps"] <= 10_000_000)
            speeds.extend(row["first_contact_speed_m_s"] for row in episodes if row["first_contact_speed_m_s"] is not None)
            labeled += count
            corrected += record["corrected_steps"]
        if corrected != record["corrected_steps_total"]:
            raise ValueError(f"Cumulative applied-correction count differs: {directory}")
        if steps in FORMAL_CHECKPOINTS:
            checkpoints.append(verify_checkpoint(run, state_path, record))

    if through == FINAL_STEPS:
        complete = read(run / "complete.json")
        if (complete["policy_interactions"], complete["block"], complete["checkpoint_sha256"],
                complete["labeled_policy_steps"], complete["corrected_steps_total"]) != (
                through, end, checkpoints[-1]["sha256"], labeled, corrected):
            raise ValueError("Completion receipt differs from the verified rollout ledger")
        if sorted(p.name for p in journal.iterdir() if not p.name.startswith(".")) != [f"{i:04d}" for i in range(end + 1)]:
            raise ValueError("Formal rollout ledger contains unexpected blocks")
    return {
        "training_seed": manifest["training_seed"], "verified_policy_interactions": through, "verified_blocks": end,
        "optimizer_updates": record["optimizer_updates"], "training_elapsed_s": record["training_elapsed_s"],
        "demonstration_interactions": manifest["reference_interactions"], "reference_action_steps": 0,
        "labeled_policy_steps": labeled, "applied_learned_correction_steps": corrected, "checkpoints": checkpoints,
        "training_outcomes": dict(outcomes),
        "p95_training_first_contact_speed_m_s": float(np.quantile(speeds, .95)) if speeds else None,
        "training_contact_window": {"step_interval": [9_000_000, 10_000_000],
                                    "completed_episodes": sum(window.values()), "settled": window["settled"]},
    }


def pair_initial_states(left, right, columns=("state", "color", "target")):
    left_key = [(row["seed"], tuple(row["initial_obs_sha256"][key] for key in columns)) for row in left]
    right_key = [(row["seed"], tuple(row["initial_obs_sha256"][key] for key in columns)) for row in right]
    if left_key != right_key:
        raise ValueError("Compared episodes do not share their fixed initial observations")


def audit_evaluation(run, protocol, split, checkpoint):
    steps, digest = checkpoint["steps"], checkpoint["sha256"]
    root = run / "evaluation" / split / str(steps)
    recorded = read(root / "summary.json")
    if (recorded["split"] != split or recorded["policy_interactions"] != steps
            or recorded["groups"].keys() != protocol[split].keys()):
        raise ValueError(f"Incomplete frozen evaluation: {root}")
    results, episodes = {}, {}
    for group, settings in protocol[split].items():
        saved = recorded["groups"][group]
        if (saved["condition"], saved["policy_interactions"], saved["checkpoint_sha256"]) != (group, steps, digest):
            raise ValueError(f"Evaluation summary names a different checkpoint or condition: {root / group}")
        native = group == "native"
        layout, scene_hashes = {}, {}
        if group in protocol["layouts"]:
            definition = protocol["layouts"][group]
            scene = Path(definition["scene"])
            layout_path = Path(definition["layout"])
            if sha(scene) != definition["scene_sha256"] or sha(layout_path) != definition["layout_sha256"]:
                raise ValueError(f"Frozen layout files differ: {group}")
            layout = read(layout_path)
            scene_hashes = {str(scene): definition["scene_sha256"]}
        shards = [Path(path) for path in saved["shards"]]
        for shard in shards:
            manifest = read(shard / "manifest.json")
            if (manifest["runtime"] != protocol["runtime"] or manifest["layout"] != layout
                    or manifest["mode"] != ("native" if native else "contact")
                    or manifest["checkpoint_sha256"] != digest or manifest.get("scene_sha256", {}) != scene_hashes):
                raise ValueError(f"Evaluation used another environment or checkpoint: {shard}")
        rows = load_scored_episodes(shards, digest, settings["seeds"])
        actual = summarize(rows, native, settings)
        if any(saved[key] != value for key, value in actual.items()):
            raise ValueError(f"Evaluation summary differs from case records: {root / group}")
        results[group], episodes[group] = actual, rows
    pair_initial_states(episodes["native"], episodes["nominal"])
    directions = [name for name in results if name.startswith(("left-", "right-"))]
    pair_initial_states(*(episodes[name] for name in directions), columns=("state",))
    if split == "holdout" and recorded["accepted"] != all(row["passed"] for row in results.values()):
        raise ValueError("Holdout acceptance receipt differs from recomputed results")
    return results, episodes


def paired_difference(residual, control, native):
    pair_initial_states(residual, control)
    key = "native_success" if native else "contact_success"
    new_only = sum(a[key] and not b[key] for a, b in zip(residual, control))
    control_only = sum(b[key] and not a[key] for a, b in zip(residual, control))
    count = len(residual)
    # Two 97.5% exact binomial intervals give joint coverage of at least 95%.
    # The paired risk difference is the difference of the discordant probabilities.
    new_ci = binomtest(new_only, count).proportion_ci(confidence_level=.975)
    control_ci = binomtest(control_only, count).proportion_ci(confidence_level=.975)
    return {"success_rate_difference": (new_only - control_only) / count, "new_only": new_only,
            "control_only": control_only,
            "paired_bonferroni_exact_95_percent_interval": [new_ci.low - control_ci.high, new_ci.high - control_ci.low]}


def audit_development(run, protocol, checkpoints):
    if protocol["frozen_checkpoints"] != list(FORMAL_CHECKPOINTS):
        raise ValueError("Validation protocol uses different checkpoint positions")
    development, changes = {}, []
    previous = None
    metrics = ("p95_first_contact_speed_m_s", "median_settle_margin_s")
    for checkpoint in checkpoints:
        steps = checkpoint["steps"]
        groups, episodes = audit_evaluation(run, protocol, "development", checkpoint)
        development[steps] = groups
        if previous is not None:
            earlier, earlier_episodes = previous
            earlier_groups = development[earlier]
            compared = {}
            for condition, rows in episodes.items():
                current, before = groups[condition], earlier_groups[condition]
                delta = paired_difference(rows, earlier_episodes[condition], condition == "native")
                delta["descriptive_change_in_metrics"] = {key: current[key] - before[key]
                                                          for key in metrics if key in current and key in before}
                compared[condition] = delta
            changes.append({"from_steps": earlier, "to_steps": steps, "groups": compared})
        previous = steps, episodes
    return development, changes


def evaluate_controls(output, protocol, archive, controls, final_episodes, jobs):
    tasks, groups = [], {}
    score = Path(__file__).with_name("residual_score.py")
    for method, training in controls.items():
        _, digest = verified_ppo_checkpoint(training, FINAL_STEPS)
        for group in ("native", "nominal"):
            settings = protocol["holdout"][group]
            start, end = settings["seeds"]
            shards = []
            for first in range(start, end + 1, 50):
                last = min(first + 49, end)
                directory = output / "controls" / method / group / f"{first}-{last}"
                command = [sys.executable, str(score), str(directory), "--ppo-training", str(training),
                           "--archive", str(archive), "--seeds", str(first), str(last)]
                if group == "native":
                    command.append("--native")
                shards.append(directory)
                tasks.append((directory, command))
            groups[method, group] = (settings, digest, shards)
    run_score_jobs(tasks, jobs)
    results, pair_rows = {}, []
    for (method, group), (settings, digest, shards) in groups.items():
        native = group == "native"
        for shard in shards:
            manifest = read(shard / "manifest.json")
            if (manifest["runtime"] != protocol["runtime"]
                    or manifest["mode"] != ("native" if native else "contact") or manifest["layout"]):
                raise ValueError(f"PPO control used a different environment: {shard}")
        rows = load_scored_episodes(shards, digest, settings["seeds"])
        paired = final_episodes[group]
        result = summarize(rows, native, settings)
        result.update(policy_interactions=FINAL_STEPS, checkpoint_sha256=digest,
                      **paired_difference(paired, rows, native))
        results.setdefault(method, {})[group] = result
        key = "native_success" if native else "contact_success"
        pair_rows.extend({"control": method, "condition": group, "seed": a["seed"],
                          "residual_success": a[key], "control_success": b[key]} for a, b in zip(paired, rows))
    write_csv(output / "paired-controls.csv", pair_rows)
    return results


def write_csv(path, rows):
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_report(output, report):
    training = report["training"]
    labels = {"native": "原版原垫", "nominal": "严格停稳原垫",
              "left-35cm": "左移 35 厘米", "right-35cm": "右移 35 厘米", "apartment": "公寓"}
    lines = [
        "# VisFly 降落实验正式结果", "",
        f"种子 {training['training_seed']} 完成 {training['verified_policy_interactions']:,} 个策略交互步，"
        f"共 {training['verified_blocks']} 批。{training['demonstration_interactions']:,} 步参考示范单独记账，"
        f"策略采样中混入参考动作的步数为 {training['reference_action_steps']}。", "",
        "| 独立留出条件 | 成功次数 | 单侧 95% 下界 | 垫外成功 | 触地速度 P95 | 验收 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, row in report["holdout"].items():
        status = "通过" if row["passed"] else "未达到门槛"
        speed = f"{row['p95_first_contact_speed_m_s']:.3f} m/s" if "p95_first_contact_speed_m_s" in row else "—"
        lines.append(f"| {labels[name]} | {row['successes']}/{row['episodes']} | {row['one_sided_95_percent_lower']:.2%} | "
                     f"{row['outside_successes']}/{row['outside_starts']} | {speed} | {status} |")
    lines += ["", "| 同起点 PPO 对照 | 策略训练步 | 原版原垫 | 严格停稳原垫 |", "| --- | ---: | ---: | ---: |"]
    for method, label in (("original", "原版 PPO"), ("demonstration", "示范初始化后继续 PPO")):
        native, contact = (report["ppo_controls"][method][key] for key in ("native", "nominal"))
        lines.append(f"| {label} | {native['policy_interactions']:,} | {native['successes']}/{native['episodes']} | "
                     f"{contact['successes']}/{contact['episodes']} |")
    lines += [
        "", "论文图 7 末段的约 95.94% 为原训练曲线的图像估读值。上表各比例来自固定权重和预先冻结的留出起点。"
        "本机控制组的差值按同起点配对计算，由两种单边成功比例的二项精确区间合成 95% 差值区间。"
        " [VisFly 论文图 7](https://arxiv.org/html/2407.14783v4#S4.SS3)",
        "", "[数字汇总](summary.json) · [配对逐回合结果](paired-controls.csv) · [冻结检查点曲线数据](fixed-start-success.csv)",
    ]
    path = output / "REPORT.md"
    temporary = path.with_suffix(".partial")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)
    write_json(output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("training_code", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--protocol", type=Path, help="Frozen validation protocol JSON")
    parser.add_argument("--original-ppo", type=Path)
    parser.add_argument("--demonstration-ppo", type=Path)
    parser.add_argument("--audit-through", type=int,
                        help="Audit a training prefix and, with --protocol, its fixed-start development trials")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.audit_through is not None:
        audit = audit_training(run, args.training_code.resolve(), args.audit_through)
        if args.protocol:
            development, changes = audit_development(run, read(args.protocol), audit["checkpoints"])
            audit.update(development=development, development_paired_changes=changes)
        print(json.dumps(audit))
        return
    if not (args.protocol and args.original_ppo and args.demonstration_ppo and args.jobs > 0):
        parser.error("the final report requires the frozen protocol, both local controls and a positive job count")
    output = run / "final-report"
    output.mkdir(exist_ok=True)
    with (output / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = audit_training(run, args.training_code.resolve(), FINAL_STEPS)
        protocol = read(args.protocol)
        development, changes = audit_development(run, protocol, audit["checkpoints"])
        holdout, episodes = audit_evaluation(run, protocol, "holdout", audit["checkpoints"][-1])
        controls = {"original": args.original_ppo.resolve(), "demonstration": args.demonstration_ppo.resolve()}
        compared = evaluate_controls(output, protocol, args.archive.resolve(), controls, episodes, args.jobs)
        write_csv(output / "fixed-start-success.csv", [
            {"policy_interactions": steps, "condition": group,
             **{key: row[key] for key in ("episodes", "successes", "rate", "one_sided_95_percent_lower")}}
            for steps, groups in development.items() for group, row in groups.items()
        ])
        write_report(output, {"training": audit, "development": development, "development_paired_changes": changes,
                              "holdout": holdout,
                              "holdout_accepted": all(row["passed"] for row in holdout.values()),
                              "ppo_controls": compared, "validation_protocol_sha256": sha(args.protocol)})


if __name__ == "__main__":
    main()
