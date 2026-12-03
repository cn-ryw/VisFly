"""Freeze and evaluate the formal visual landing study without using holdout data for selection."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import beta

from contact_landing import make_contact_env, measure_surfaces
from landing_layouts import create_layout
from paper_landing import ARCHIVE, SCENE, TARGET, load_example, reset_seed, sha, write_json
from train_residual import FORMAL_CHECKPOINTS
from training_success import rolling_success


DEVELOPMENT_SEEDS = (51_100, 51_199)
HOLDOUT_NOMINAL_SEEDS = (57_000, 57_499)
HOLDOUT_MOVED_SEEDS = (58_000, 58_199)
HOLDOUT_APARTMENT_SEEDS = (59_000, 59_199)


def read(path):
    return json.loads(path.read_text())


def apartment_layout(assets, directory):
    source = assets / "configs/scenes/apt_0.scene_instance.json"
    scene = read(source)
    marker, = read(assets / SCENE)["object_instances"]
    # A sub-millimeter lift makes the marker visible above the apartment floor mesh.
    marker["translation"][1] += .0008
    scene["object_instances"].append(marker)
    folder = directory / "datasets/spy_datasets/configs/apt_0_landing"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "apt_0_landing.scene_instance.json"
    write_json(path, scene)
    layout = {"scene_path": str(folder), "pad_xy": list(TARGET[:2])}
    write_json(directory / "layout.json", layout)
    write_json(directory / "scene-provenance.json", {"source": str(source), "source_sha256": sha(source),
                                                    "marker_source_sha256": sha(assets / SCENE), "marker_lift_m": .0008,
                                                    "scene": str(path), "scene_sha256": sha(path)})


def prepare(rl, runtime, directory):
    path = directory / "validation-protocol.json"
    if path.exists():
        protocol = read(path)
        if protocol["runtime"] != runtime:
            raise ValueError("Validation runtime differs from the frozen protocol")
        for layout in protocol["layouts"].values():
            if sha(Path(layout["scene"])) != layout["scene_sha256"] or sha(Path(layout["layout"])) != layout["layout_sha256"]:
                raise ValueError(f"Frozen layout changed: {layout}")
        return protocol
    layouts = directory / "layouts"
    assets = Path(runtime["source"]) / "datasets/spy_datasets"
    for cm in (30, 35):
        for direction, shift in (("left", 1), ("right", -1)):
            create_layout(assets / SCENE, layouts / f"{direction}-{cm}cm", (TARGET[0], shift * cm / 100))
    apartment_layout(assets, layouts / "apartment")
    definitions = {}
    for folder in sorted(p for p in layouts.iterdir() if (p / "scene-provenance.json").exists()):
        layout = folder / "layout.json"
        physical = read(folder / "scene-provenance.json")
        env = make_contact_env(rl, "shaped", **read(layout))
        try:
            reset_seed(env, 56_600)
            measure_surfaces(env)
        finally:
            env.close()
        definitions[folder.name] = {**physical, "layout": str(layout), "layout_sha256": sha(layout)}
    protocol = {
        "runtime": runtime, "layouts": definitions, "frozen_checkpoints": list(FORMAL_CHECKPOINTS),
        "development": {
            "native": {"seeds": list(DEVELOPMENT_SEEDS)}, "nominal": {"seeds": list(DEVELOPMENT_SEEDS)},
            "left-30cm": {"seeds": list(DEVELOPMENT_SEEDS)}, "right-30cm": {"seeds": list(DEVELOPMENT_SEEDS)},
        },
        "holdout": {
            "native": {"seeds": list(HOLDOUT_NOMINAL_SEEDS), "min_lower_bound": .96},
            "nominal": {"seeds": list(HOLDOUT_NOMINAL_SEEDS), "min_lower_bound": .96},
            "left-35cm": {"seeds": list(HOLDOUT_MOVED_SEEDS), "min_rate": .90},
            "right-35cm": {"seeds": list(HOLDOUT_MOVED_SEEDS), "min_rate": .90},
            "apartment": {"seeds": list(HOLDOUT_APARTMENT_SEEDS), "min_rate": .90},
        },
    }
    write_json(path, protocol)
    return protocol


def run_score_jobs(tasks, jobs):
    def call(task):
        directory, command = task
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "evaluation.log").open("a") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for _ in pool.map(call, tasks):
            pass


def load_scored_episodes(cohorts, digest, seeds):
    rows = []
    for folder in cohorts:
        summary = read(folder / "summary.json")
        if summary.get("checkpoint_sha256") != digest:
            raise ValueError(f"Mixed checkpoint in {folder}")
        first, last = summary["seeds_inclusive"]
        if summary["episodes"] != last - first + 1:
            raise ValueError(f"Incorrect episode count in {folder}")
        for seed in range(first, last + 1):
            path = folder / f"seed_{seed}.json"
            row = read(path)
            if "file_sha256" in row and sha(path.with_suffix(".npz")) != row["file_sha256"]:
                raise ValueError(f"Retained trace fingerprint mismatch: {path}")
            if row.get("checkpoint_sha256", digest) != digest:
                raise ValueError(f"Mixed checkpoint in retained case: {path}")
            rows.append(row)
    start, end = seeds
    if [row["seed"] for row in rows] != list(range(start, end + 1)):
        raise ValueError("Missing or duplicated fixed seeds")
    return rows


def evaluate_cohorts(run, protocol, args):
    score_script = args.score_script or Path(__file__).with_name("residual_score.py")
    steps = args.steps or (FORMAL_CHECKPOINTS if args.split == "development" else (FORMAL_CHECKPOINTS[-1],))
    if args.split == "holdout":
        published = read(run / "complete.json")
        if tuple(steps) != (FORMAL_CHECKPOINTS[-1],) or published["policy_interactions"] != FORMAL_CHECKPOINTS[-1]:
            raise ValueError("Holdout evaluation requires the frozen full-budget checkpoint")
    destination = run / "evaluation" / args.split
    tasks, groups = [], {}
    for count in steps:
        if count not in FORMAL_CHECKPOINTS:
            raise ValueError(f"Steps are not a frozen checkpoint: {count}")
        checkpoint = run / "checkpoints" / f"steps_{count:08d}.pt"
        digest = read(checkpoint.with_suffix(".json"))["checkpoint_sha256"]
        if sha(checkpoint) != digest:
            raise ValueError(f"Evaluation checkpoint hash mismatch: {checkpoint}")
        if args.split == "holdout" and digest != published["checkpoint_sha256"]:
            raise ValueError("Holdout checkpoint differs from completed training")
        for name, settings in protocol[args.split].items():
            if args.condition and name not in args.condition:
                continue
            key = (count, name)
            start, end = settings["seeds"]
            cohorts = []
            for first in range(start, end + 1, 50):
                last = min(first + 49, end)
                directory = destination / str(count) / name / f"{first}-{last}"
                command = [sys.executable, str(score_script), str(directory), "--checkpoint", str(checkpoint),
                           "--archive", str(args.archive), "--seeds", str(first), str(last)]
                if name == "native":
                    command.append("--native")
                if name in protocol["layouts"]:
                    command += ["--layout", protocol["layouts"][name]["layout"]]
                tasks.append((directory, command))
                cohorts.append(directory)
            groups[key] = (digest, settings, cohorts)

    run_score_jobs(tasks, args.jobs)

    by_checkpoint = {}
    for (count, name), (digest, settings, cohorts) in groups.items():
        rows = load_scored_episodes(cohorts, digest, settings["seeds"])
        summary = summarize(rows, name == "native", settings)
        summary.update(condition=name, policy_interactions=count, checkpoint_sha256=digest, shards=[str(p) for p in cohorts])
        write_json(destination / str(count) / name / "summary.json", summary)
        by_checkpoint.setdefault(count, {})[name] = (summary, rows)
        print(f"{args.split} {count} {name} {summary['successes']}/{summary['episodes']}", flush=True)

    for count, cohorts in by_checkpoint.items():
        if args.condition:
            continue
        for a, b, hashes in (("native", "nominal", ("state", "color", "target")),
                             (("left-35cm" if args.split == "holdout" else "left-30cm"),
                              ("right-35cm" if args.split == "holdout" else "right-30cm"), ("state",))):
            first, second = cohorts[a][1], cohorts[b][1]
            if [(r["seed"], {key: r["initial_obs_sha256"][key] for key in hashes}) for r in first] != [
                    (r["seed"], {key: r["initial_obs_sha256"][key] for key in hashes}) for r in second]:
                raise ValueError(f"Initial states disagree in the {a}/{b} pairing")
        write_json(destination / str(count) / "summary.json", {
            "split": args.split, "policy_interactions": count, "paired_initial_states_verified": True,
            "groups": {name: result[0] for name, result in cohorts.items()},
            "accepted": all(result[0]["passed"] for result in cohorts.values()) if args.split == "holdout" else None,
        })


def summarize(rows, native, settings):
    success = "native_success" if native else "contact_success"
    outcome = "native_outcome" if native else "outcome"
    good = sum(row[success] for row in rows)
    count = len(rows)
    rate = good / count
    lower = float(beta.ppf(.05, good, count - good + 1)) if good else 0.
    passed = lower >= settings["min_lower_bound"] if "min_lower_bound" in settings else rate >= settings.get("min_rate", 0.)
    summary = {"episodes": count, "successes": good, "rate": rate, "one_sided_95_percent_lower": lower,
               "seeds_inclusive": settings["seeds"], "passed": passed, "condition_config": settings,
               "outcomes": dict(Counter(row[outcome] for row in rows)),
               "evaluation_interactions": sum(row["steps"] for row in rows),
               "outside_starts": sum(row["start_outside"] for row in rows),
               "outside_successes": sum(row["start_outside"] and row[success] for row in rows)}
    if "correction_steps" in rows[0]:
        summary.update(episodes_with_correction=sum(bool(row["correction_steps"]) for row in rows),
                       first_observation_valid=sum(row["target_available_on_first_step"] for row in rows))
    for key in ("first_contact_speed_m_s", "settle_margin_s"):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            summary[f"median_{key}"] = float(np.median(values))
            summary[f"p95_{key}"] = float(np.quantile(values, .95))
    return summary


def plot_training(run, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = read(run / "progress.json")["block"]
    events = [row for index in range(1, count + 1) for row in read(run / "journal" / f"{index:04d}" / "record.json")["episodes"]]
    series = list(rolling_success(events))
    if not series:
        return
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "training-success.csv"
    temporary_csv = csv_path.with_suffix(".partial")
    with temporary_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(series[0]))
        writer.writeheader()
        writer.writerows(series)
    temporary_csv.replace(csv_path)
    points = {row["agent_steps"]: row["training_success_rate_last_100"] * 100
              for row in series if row["window_count"] == 100}
    if not points:
        return
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
    figure, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    unit = 1.e6 if max(points) >= 100_000 else 1.e3
    ax.step(np.asarray(list(points)) / unit, list(points.values()), where="post", label="训练停稳率", color="#116c5b")
    for group, label, color in (("nominal", "固定起点停稳率", "#9c5228"), ("native", "固定起点原版成功率", "#234690")):
        results = [read(p) for p in (run / "evaluation" / "development").glob(f"*/{group}/summary.json")]
        results.sort(key=lambda row: row["policy_interactions"])
        if results:
            ax.plot([r["policy_interactions"] / unit for r in results], [100. * r["rate"] for r in results],
                    "o--", label=label, color=color)
    ax.set(title="视觉降落的训练与固定起点评估", ylabel="成功率（%）",
           xlabel="策略累计训练交互（百万步）" if unit == 1.e6 else "策略累计训练交互（千步）",
           ylim=(-2, 103))
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    temporary = output / "training-and-development.partial.png"
    figure.savefig(temporary, dpi=160)
    plt.close(figure)
    temporary.replace(output / "training-and-development.png")


def replay_holdout(rl, run, protocol):
    from replay import render_case

    output = run / "figures"
    output.mkdir(exist_ok=True)
    summary = read(run / "evaluation" / "holdout" / str(FORMAL_CHECKPOINTS[-1]) / "summary.json")
    clips = []
    for name in ("nominal", "apartment"):
        layout = read(Path(protocol["layouts"][name]["layout"])) if name in protocol["layouts"] else None
        outcomes = {}
        for shard in summary["groups"][name]["shards"]:
            for trace in sorted(Path(shard).glob("seed_*.npz")):
                row = read(trace.with_suffix(".json"))
                outcomes.setdefault(row["contact_success"], (trace.parent, row["seed"]))
        for passed, (folder, seed) in outcomes.items():
            label = "success" if passed else "failure"
            clips.append(render_case(rl, folder, output, f"{name}-{label}", seed, layout=layout))
    write_json(output / "replays.json", {"cases": clips})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--score-script", type=Path)
    parser.add_argument("--split", choices=("prepare", "development", "holdout", "plot", "replay"), required=True)
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--condition", action="append")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("give a positive number of evaluation workers")
    run, directory = args.run.resolve(), args.protocol.resolve()
    args.archive = args.archive.resolve()
    if args.score_script:
        args.score_script = args.score_script.resolve()
    if args.split == "plot":
        plot_training(run, run / "figures")
        return
    rl, runtime = load_example(args.archive)
    directory.mkdir(parents=True, exist_ok=True)
    protocol = prepare(rl, runtime, directory)
    if args.split == "replay":
        replay_holdout(rl, run, protocol)
    elif args.split != "prepare":
        if args.condition and set(args.condition) - protocol[args.split].keys():
            parser.error("unknown validation condition")
        evaluate_cohorts(run, protocol, args)


if __name__ == "__main__":
    main()
