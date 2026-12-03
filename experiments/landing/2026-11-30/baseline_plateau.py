"""Diagnose the archived PPO plateau from verified local development episodes."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from paper_landing import PROTOCOL, sha, write_json
from residual_study_report import pair_initial_states
from residual_validation import load_scored_episodes, read


def diagnose(source, output):
    settings = read(PROTOCOL)["low_speed"]
    center = np.asarray(settings["center_xy_m"])
    half_width = settings["half_width_m_exclusive"]
    paired = read(source / "paired-summary.json")
    seeds = paired["seeds_inclusive"]
    groups, episodes = {}, {}
    for method in ("original", "improved"):
        cohort = source / method / "native"
        manifest = read(cohort / "manifest.json")
        digest = manifest["checkpoint_sha256"]
        if (manifest["mode"] != "native" or manifest.get("layout") not in (None, {})
                or sha(Path(manifest["checkpoint"])) != digest):
            raise ValueError(f"Expected the original-pad native trial and its archived checkpoint: {cohort}")
        rows = load_scored_episodes([cohort], digest, seeds)
        episodes[method] = rows
        start = np.array([(row["initial_x_m"], row["initial_y_m"]) for row in rows])
        end = np.array([(row["final_x_m"], row["final_y_m"]) for row in rows])
        inside = (np.abs(start - center) < half_width).all(axis=1)
        wins = np.array([row["native_success"] for row in rows], dtype=bool)
        altitude = np.array([row["final_z_m"] for row in rows])
        groups[method] = {
            "inside_starts": int(inside.sum()), "inside_successes": int((inside & wins).sum()),
            "outside_starts": int((~inside).sum()), "outside_successes": int((~inside & wins).sum()),
            "max_terminal_horizontal_displacement_m": float(np.linalg.norm(end - start, axis=1).max()),
            "terminal_altitude_m_min_median_max": [float(v) for v in (altitude.min(), np.median(altitude), altitude.max())],
            "native_outcomes": dict(Counter(row["native_outcome"] for row in rows)),
            "checkpoint_sha256": digest,
        }
        if method == "original":
            positions, success = start - center, wins
    pair_initial_states(episodes["original"], episodes["improved"])

    exemplars = []
    for path in sorted((source / "original" / "native").glob("seed_*.npz")):
        with np.load(path) as data:
            xy, thrust = data["position"][:, :2], data["action"][:, 0]
            exemplars.append({"seed": int(path.stem.split("_")[-1]), "trace_sha256": sha(path),
                              "max_xy_excursion_m": float(np.linalg.norm(xy - xy[0], axis=1).max()),
                              "normalized_thrust_range": [float(thrust.min()), float(thrust.max())]})
    output.mkdir(parents=True, exist_ok=True)
    plot_starts(positions, success, half_width, output / "ppo-starts-and-outcomes.png")
    write_json(output / "ppo-baseline-mechanism.json", {"seeds_inclusive": seeds, "pad_half_width_m": half_width,
               "paired_initial_observations_verified": True, "methods": groups, "original_retained_traces": exemplars})


def plot_starts(positions, success, half_width, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
    figure, ax = plt.subplots(figsize=(6.4, 6.0), layout="constrained")
    ax.add_patch(Rectangle((-half_width, -half_width), 2 * half_width, 2 * half_width,
                           edgecolor="#395272", facecolor="#eaf1f9", linewidth=1.5, label="垫面范围"))
    for mask, color, label, marker in ((success, "#0a7660", "原版判定成功", "o"),
                                       (~success, "#ac482c", "原版判定失败", "x")):
        ax.scatter(*positions[mask].T, color=color, s=21, marker=marker, label=label, zorder=3)
    ax.set(title="原版 PPO 千万步权重的起点与试飞结果", xlabel="起点相对垫心的 X（米）",
           ylabel="起点相对垫心的 Y（米）", xlim=(-.54, .54), ylim=(-.54, .54), aspect="equal")
    ax.set_xticks([-.5, -.25, 0, .25, .5])
    ax.set_yticks([-.5, -.25, 0, .25, .5])
    ax.grid(True, alpha=.22)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=3, frameon=False)
    temporary = path.with_suffix(".partial.png")
    figure.savefig(temporary, dpi=160)
    plt.close(figure)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_development", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    diagnose(args.paired_development.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
