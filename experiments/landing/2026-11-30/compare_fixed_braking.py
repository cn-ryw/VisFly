"""Compare a frozen learned policy with the preset visual descent rule on paired starts."""
import argparse
from pathlib import Path
import sys

from paper_landing import ARCHIVE, sha, write_json
from residual_score import FIXED_DESCENT_SCALE
from residual_study_report import FINAL_STEPS, audit_evaluation, paired_difference
from residual_validation import load_scored_episodes, read, run_score_jobs, summarize


def compare(run, protocol_path, archive, split, steps, jobs):
    protocol = read(protocol_path)
    if steps not in protocol["frozen_checkpoints"]:
        raise ValueError(f"Not a frozen checkpoint: {steps}")
    checkpoint = run / "checkpoints" / f"steps_{steps:08d}.pt"
    digest = sha(checkpoint)
    metadata = read(checkpoint.with_suffix(".json"))
    if (metadata["policy_interactions"], metadata["checkpoint_sha256"]) != (steps, digest):
        raise ValueError(f"Checkpoint fingerprint mismatch: {checkpoint}")
    if split == "holdout":
        complete = read(run / "complete.json")
        if steps != FINAL_STEPS or (complete["policy_interactions"], complete["checkpoint_sha256"]) != (steps, digest):
            raise ValueError("Held-out comparisons require the completed formal run")
    learned, cases = audit_evaluation(run, protocol, split, {"steps": steps, "sha256": digest})

    output = run / "evaluation" / "fixed-braking" / split / str(steps)
    scorer = Path(__file__).with_name("residual_score.py")
    sources = {name: sha(scorer.with_name(name)) for name in (
        "visual_servo.py", "vision_target.py", "contact_landing.py", "contact_physics.py",
    )}
    evaluated = read(run / "evaluation" / split / str(steps) / "summary.json")["groups"]
    for group in evaluated.values():
        for shard in group["shards"]:
            manifest = read(Path(shard) / "manifest.json")
            if any(manifest["sources"][name] != fingerprint for name, fingerprint in sources.items()):
                raise ValueError(f"Learned and fixed braking trials use different perception or flight code: {shard}")
    sources[scorer.name] = sha(scorer)

    tasks, cohorts = [], {}
    for name, settings in protocol[split].items():
        shards = []
        start, end = settings["seeds"]
        for first in range(start, end + 1, 50):
            last = min(first + 49, end)
            directory = output / name / f"{first}-{last}"
            command = [sys.executable, str(scorer), str(directory), "--fixed-braking", "--archive", str(archive),
                       "--seeds", str(first), str(last)]
            if name == "native":
                command.append("--native")
            if name in protocol["layouts"]:
                command += ["--layout", protocol["layouts"][name]["layout"]]
            tasks.append((directory, command))
            shards.append(directory)
        cohorts[name] = shards
    run_score_jobs(tasks, jobs)

    groups = {}
    for name, shards in cohorts.items():
        native = name == "native"
        layout = protocol["layouts"].get(name)
        scene_hashes = {layout["scene"]: layout["scene_sha256"]} if layout else {}
        expected = {"runtime": protocol["runtime"], "mode": "native" if native else "contact",
                    "layout": read(Path(layout["layout"])) if layout else {},
                    "controller": "fixed_visual_braking", "descent_scale": FIXED_DESCENT_SCALE, "policy_interactions": 0}
        for shard in shards:
            manifest = read(shard / "manifest.json")
            if (any(manifest[key] != value for key, value in expected.items())
                    or manifest.get("scene_sha256", {}) != scene_hashes
                    or any(manifest["sources"][key] != value for key, value in sources.items())):
                raise ValueError(f"Fixed braking trial used a different protocol: {shard}")
        settings = protocol[split][name]
        rows = load_scored_episodes(shards, None, settings["seeds"])
        fixed = summarize(rows, native, settings)
        trained = learned[name]
        metric_keys = ("p95_first_contact_speed_m_s", "median_settle_margin_s")
        groups[name] = {"learned": trained, "fixed_braking": fixed, "fixed_shards": [str(p) for p in shards],
                        "paired": paired_difference(cases[name], rows, native),
                        "descriptive_learned_minus_fixed": {key: trained[key] - fixed[key] for key in metric_keys
                                                           if key in trained and key in fixed}}
        print(f"{name} learned {trained['successes']}/{trained['episodes']}, "
              f"fixed {fixed['successes']}/{fixed['episodes']}", flush=True)
    write_json(output / "summary.json", {"split": split, "fixed_braking_descent_scale": FIXED_DESCENT_SCALE,
                                        "fixed_braking_training_interactions": 0, "fixed_braking_sources": sources,
                                        "learned_policy_interactions": steps, "learned_checkpoint_sha256": digest,
                                        "paired_initial_observations_verified": True, "groups": groups})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--split", choices=("development", "holdout"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("give a positive number of scoring jobs")
    compare(args.run.resolve(), args.protocol.resolve(), args.archive.resolve(), args.split, args.steps, args.jobs)


if __name__ == "__main__":
    main()
