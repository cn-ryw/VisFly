"""Score the oracle and visual landing controllers on frozen initial states."""
import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from contact_experiment import run_case, save_case
from contact_landing import make_contact_env, measure_surfaces, reference_action
from paper_landing import ARCHIVE, load_example, reset_seed, sha, write_json
from visual_servo import VisualLanding, oracle_landing


def measure_rollout(env, seed, controller, descent_scale=1.):
    visual = VisualLanding(env, descent_scale) if controller == "visual" else None
    actions = {"archived": lambda simulator, _: reference_action(simulator),
               "oracle": partial(oracle_landing, descent_scale=descent_scale),
               "visual": visual}
    trace, row = run_case(env, seed, actions[controller])
    dt = env.envs.dynamics.ctrl_dt
    offset = np.asarray(env.pad_xy) - trace["position"][:-1, :2]
    lateral_speed = np.linalg.norm(trace["velocity"][:-1, :2], axis=1)
    aligned = np.flatnonzero((np.max(np.abs(offset), axis=1) < .13) & (lateral_speed < .19))
    stable = np.flatnonzero(trace["settle_time_s"] > 0)
    supported = np.flatnonzero(trace["support_count"] > 0)
    impact = row["first_contact_time_s"]
    row.update(first_aligned_s=float(aligned[0] * dt) if len(aligned) else None,
               first_support_s=float((supported[0] + 1) * dt) if len(supported) else None,
               first_stable_s=float((stable[0] + 1) * dt - trace["settle_time_s"][stable[0]]) if len(stable) else None,
               settle_margin_s=round((env.max_episode_steps - row["steps"]) * dt, 6)
               if row["contact_success"] else None,
               contact_horizontal_speed_m_s=float(lateral_speed[min(int(impact / dt), len(lateral_speed) - 1)])
               if impact is not None else None)
    if visual is not None:
        valid = [det.offset_xy is not None for det, _ in visual.diagnostics]
        estimates = [offset_xy for _, offset_xy in visual.diagnostics]
        errors = [float(np.linalg.norm(a - b)) for a, b in zip(estimates, offset) if a is not None]
        trace["visual_fresh"] = np.array(valid)
        trace["visual_track_valid"] = np.array([value is not None for value in estimates])
        trace["visual_offset_xy"] = np.array([value if value is not None else (0., 0.) for value in estimates])
        trace["visual_area_pixels"] = np.array([det.area_pixels for det, _ in visual.diagnostics])
        trace["visual_touches_border"] = np.array([det.touches_border for det, _ in visual.diagnostics])
        row.update(initial_detected=valid[0], fresh_frames=sum(valid),
                   tracked_frames=len(errors), initial_projection_error_m=float(np.linalg.norm(estimates[0] - offset[0]))
                   if estimates[0] is not None else None,
                   median_projection_error_m=float(np.median(errors)) if errors else None)
    return trace, row


def evaluate(rl, provenance, output, controller, seeds, layout, descent_scale=1.):
    output.mkdir(parents=True, exist_ok=True)
    experiment = {"controller": controller, "seeds_inclusive": list(seeds), "layout": layout, "descent_scale": descent_scale,
                  "runtime": provenance, "sources": {name: sha(Path(__file__).with_name(name)) for name in
                  ("visual_servo.py", "vision_target.py", "contact_landing.py", "servo_evaluation.py")}}
    metadata = output / "manifest.json"
    if metadata.exists() and json.loads(metadata.read_text()) != experiment:
        raise ValueError("Evaluation output is registered to another protocol")
    write_json(metadata, experiment)
    started = perf_counter()
    env = make_contact_env(rl, "shaped", **layout)
    examples = set()
    rows = []
    try:
        reset_seed(env, seeds[0])
        measure_surfaces(env)
        for seed in range(seeds[0], seeds[1] + 1):
            record = output / f"seed_{seed}.json"
            if record.exists():
                row = json.loads(record.read_text())
                if "file_sha256" in row:
                    if sha(record.with_suffix(".npz")) != row["file_sha256"]:
                        raise ValueError(f"Invalid retained trace {record}")
                    examples.add(row["outcome"])
            else:
                trace, row = measure_rollout(env, seed, controller, descent_scale)
                if row["outcome"] in examples:
                    write_json(record, row)
                else:
                    row = save_case(output, trace, row)
                    examples.add(row["outcome"])
            rows.append(row)
    finally:
        env.close()
    outside = [row for row in rows if row["start_outside"]]
    summary = {"controller": controller, "seeds_inclusive": list(seeds), "episodes": len(rows), "descent_scale": descent_scale,
               "settled": sum(row["contact_success"] for row in rows), "outside_episodes": len(outside),
               "outside_settled": sum(row["contact_success"] for row in outside),
               "outcomes": dict(Counter(row["outcome"] for row in rows)), "elapsed_s": perf_counter() - started}
    for key in ("first_contact_speed_m_s", "first_aligned_s", "first_support_s", "first_stable_s",
                "settle_margin_s", "initial_projection_error_m", "median_projection_error_m"):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            summary[f"median_{key}"] = float(np.median(values))
            if key == "first_contact_speed_m_s":
                summary[f"p95_{key}"] = float(np.quantile(values, .95))
    if controller == "visual":
        summary["initial_detected"] = sum(row["initial_detected"] for row in rows)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--controller", choices=("archived", "oracle", "visual"), required=True)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--descent-scale", type=float, default=1.)
    parser.add_argument("--seeds", type=int, nargs=2, required=True)
    args = parser.parse_args()
    if not 0 <= args.seeds[0] <= args.seeds[1]:
        parser.error("give an increasing nonnegative seed range")
    if not 0 < args.descent_scale <= 1. or (args.controller == "archived" and args.descent_scale != 1.):
        parser.error("give a descent scale in (0, 1] for the oracle or visual controller")
    output = args.output.resolve()
    layout = json.loads(args.layout.read_text()) if args.layout else {}
    rl, provenance = load_example(args.archive.resolve())
    evaluate(rl, provenance, output, args.controller, args.seeds, layout, args.descent_scale)


if __name__ == "__main__":
    main()
