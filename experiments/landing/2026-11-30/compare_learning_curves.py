"""Export local landing training curves and matched fixed-start checkpoint results."""
import argparse
from collections import deque
import csv
from pathlib import Path
import sys

from paper_landing import ARCHIVE, CHECKPOINTS, ROLLOUT, sha, write_json
from residual_score import verified_ppo_checkpoint
from residual_study_report import audit_evaluation, pair_initial_states, write_csv
from residual_validation import load_scored_episodes, read, run_score_jobs


METHODS = {
    "original": "原版 PPO",
    "improved": "示范初始化后继续 PPO",
    "learned": "几何控制与学习推力修正",
}
RULES = {"original": "原版判定", "improved": "严格停稳", "learned": "严格停稳"}
GROUPS = {"native": "原版判定", "nominal": "严格停稳"}
STYLES = {"original": ("#244a86", "s"), "improved": ("#a04b32", "D"), "learned": ("#0c7661", "o")}


def control_cohorts(output, terminal, steps, method, group, seeds):
    if steps == CHECKPOINTS[-1]:
        return [terminal / method / ("contact" if group == "nominal" else group)]
    start, end = seeds
    root = output / "evaluations" / str(steps) / method / group
    return [root / f"{first}-{min(first + 49, end)}" for first in range(start, end + 1, 50)]


def score_early_controls(output, terminal, protocol, archive, controls, jobs):
    scorer = Path(__file__).with_name("residual_score.py")
    tasks = []
    for steps in CHECKPOINTS[:-1]:
        for method, training in controls.items():
            verified_ppo_checkpoint(training, steps)
            for group in GROUPS:
                seeds = protocol["development"][group]["seeds"]
                for path in control_cohorts(output, terminal, steps, method, group, seeds):
                    if (path / "summary.json").is_file():
                        continue
                    first, last = path.name.split("-")
                    command = [sys.executable, str(scorer), str(path), "--ppo-training", str(training),
                               "--ppo-steps", str(steps), "--archive", str(archive), "--seeds", first, last]
                    if group == "native":
                        command.append("--native")
                    tasks.append((path, command))
    run_score_jobs(tasks, jobs)


def training_curves(run, controls):
    curves = {}
    for method, path in controls.items():
        verified_ppo_checkpoint(path, CHECKPOINTS[-1])
        with (path / "training.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        expected = list(range(ROLLOUT, CHECKPOINTS[-1] + 1, ROLLOUT))
        if [int(row["agent_steps"]) for row in records] != expected:
            raise ValueError(f"PPO training log misses an update: {path}")
        curves[method] = [(int(row["agent_steps"]), float(row["native_success_rate"]))
                          for row in records if int(row["finished_episodes"]) >= 100]
    progress = read(run / "progress.json")
    window = deque(maxlen=100)
    points = []
    for block in range(1, progress["block"] + 1):
        record = read(run / "journal" / f"{block:04d}" / "record.json")
        if record["policy_interactions"] != block * ROLLOUT:
            raise ValueError(f"Learned training ledger misses a rollout: {block}")
        window.extend(row["outcome"] == "settled" for row in record["episodes"])
        if len(window) == 100:
            points.append((record["policy_interactions"], sum(window) / 100))
    if points and points[-1] != (progress["policy_interactions"], progress["strict_training_success_last_100"]):
        raise ValueError("Learned training success differs from its recorded rolling window")
    curves["learned"] = points
    return curves, progress["policy_interactions"]


def fixed_start_curves(run, output, terminal, protocol, controls):
    curves = []
    development = run / "evaluation" / "development"
    start = run / "checkpoints" / "steps_00000000.pt"
    start_groups, initial = audit_evaluation(run, protocol, "development", {"steps": 0, "sha256": sha(start)})
    for steps in CHECKPOINTS:
        if steps == 0:
            for group in GROUPS:
                summary = start_groups[group]
                curves.append(development_point("learned", 0, group, summary["successes"], summary["episodes"]))
        elif (development / str(steps) / "summary.json").is_file():
            path = run / "checkpoints" / f"steps_{steps:08d}.pt"
            groups, episodes = audit_evaluation(run, protocol, "development", {"steps": steps, "sha256": sha(path)})
            for group in GROUPS:
                pair_initial_states(initial[group], episodes[group])
                summary = groups[group]
                curves.append(development_point("learned", steps, group, summary["successes"], summary["episodes"]))

        for method, training in controls.items():
            path, digest = verified_ppo_checkpoint(training, steps)
            for group in GROUPS:
                settings = protocol["development"][group]
                cohorts = control_cohorts(output, terminal, steps, method, group, settings["seeds"])
                if any(not (folder / "summary.json").is_file() for folder in cohorts):
                    continue
                native = group == "native"
                for folder in cohorts:
                    manifest = read(folder / "manifest.json")
                    if (manifest["runtime"] != protocol["runtime"] or manifest.get("layout") not in (None, {})
                            or manifest["mode"] != ("native" if native else "contact")
                            or manifest["checkpoint"] != str(path) or manifest["checkpoint_sha256"] != digest):
                        raise ValueError(f"PPO comparison uses a different checkpoint or environment: {folder}")
                episodes = load_scored_episodes(cohorts, digest, settings["seeds"])
                pair_initial_states(initial[group], episodes)
                success = "native_success" if native else "contact_success"
                curves.append(development_point(method, steps, group, sum(row[success] for row in episodes), len(episodes)))
    return curves


def development_point(method, steps, group, successes, episodes):
    return {"method": method, "policy_interactions": steps, "condition": group,
            "successes": successes, "episodes": episodes, "rate": successes / episodes}


def draw_curves(output, training, development):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(9.8, 4.8), layout="constrained")
    for method, points in training.items():
        if points:
            ax.step([n / 1.e6 for n, _ in points], [p * 100 for _, p in points], where="post",
                    label=f"{METHODS[method]}（{RULES[method]}）", color=STYLES[method][0], linewidth=1.2)
    ax.set(title="训练成功率（最近 100 个已结束训练回合）")
    ax.legend(loc="center right", frameon=False)
    save_figure(plt, fig, [ax], output / "training-success.png")

    fig, axes = plt.subplots(2, 1, figsize=(9.8, 6.4), sharex=True, layout="constrained")
    fig.suptitle("同一批起点的独立试飞（原垫，各条件 100 回合）")
    for ax, (group, title) in zip(axes, GROUPS.items()):
        ax.set_title(title, loc="left")
        for method, label in METHODS.items():
            rows = [row for row in development if row["method"] == method and row["condition"] == group]
            if rows:
                color, marker = STYLES[method]
                ax.plot([row["policy_interactions"] / 1.e6 for row in rows], [100 * row["rate"] for row in rows],
                        marker=marker, fillstyle="none", linestyle="--", label=label, color=color)
    axes[0].legend(loc="center right", frameon=False)
    save_figure(plt, fig, axes, output / "fixed-start-success.png")


def save_figure(plt, figure, axes, path):
    for ax in axes:
        ax.set(xlim=(-.15, 10.18), ylim=(-3., 104.), ylabel="成功率（%）")
        ax.set_xticks([0, 2.5, 5, 7.5, 10], ["0", "2.5", "5", "7.5", "10"])
        ax.grid(True, axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("策略累计训练交互（百万步）")
    temporary = path.with_suffix(".partial.png")
    figure.savefig(temporary, dpi=160)
    plt.close(figure)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("improved", type=Path)
    parser.add_argument("terminal_development", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--score-controls", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("give a positive number of scoring jobs")
    run, output, terminal = args.run.resolve(), args.output.resolve(), args.terminal_development.resolve()
    controls = {"original": args.original.resolve(), "improved": args.improved.resolve()}
    protocol = read(args.protocol)
    output.mkdir(parents=True, exist_ok=True)
    if args.score_controls:
        score_early_controls(output, terminal, protocol, args.archive.resolve(), controls, args.jobs)
    curves, through = training_curves(run, controls)
    development = fixed_start_curves(run, output, terminal, protocol, controls)
    write_csv(output / "training-success.csv", [
        {"method": method, "policy_interactions": steps, "success_rate_last_100": rate, "criterion": RULES[method]}
        for method, points in curves.items() for steps, rate in points
    ])
    write_csv(output / "fixed-start-success.csv", development)
    draw_curves(output, curves, development)
    write_json(output / "summary.json", {"learned_training_steps": through, "training_rules": RULES,
                                        "fixed_start_checkpoints": development,
                                        "protocol_sha256": sha(args.protocol)})


if __name__ == "__main__":
    main()
