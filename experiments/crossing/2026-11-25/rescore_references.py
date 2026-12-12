"""Score frozen reference policies on a completed replication's held-out starts."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from run_evaluation import ARMS, HERE, measure, publish, read, sha256
from summarize_pairs import compare, load_cohort

PLAN = read(HERE.parent / "2026-12-12-review/proposed-comparison.json")
FINAL = PLAN["checkpoints"][-1]


def verify_files(source, entries):
    if {e["arm"] for e in entries} != set(ARMS) or len(entries) != 2:
        raise ValueError("Expected exactly two final weights")
    for entry in entries:
        path = source / "train" / entry["arm"] / f"PPO_{FINAL}.zip"
        if entry["step"] != FINAL or sha256(path) != entry["sha256"]:
            raise ValueError(f"Unexpected final weight: {path}")


def rescore(run, source, entries, python):
    verify_files(source, entries)
    dest = run / "references" / source.name
    for sub in ("setup", "logs", "evaluation/holdout"):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    for relative in ("source", "setup/renderer-lib", "setup/protocol.json", "evaluation/holdout/baseline", "train"):
        link = dest / relative
        target = (source if relative == "train" else run) / relative
        if not link.exists():
            link.symlink_to(target)
        if link.resolve() != target.resolve():
            raise ValueError(f"Wrong reference link: {link}")
    lock = dict(protocol_sha256=sha256(dest / "setup/protocol.json"), holdout_weights=entries)
    selection = dest / "selection.json"
    if selection.exists():
        if read(selection) != lock:
            raise ValueError("Different frozen reference roster")
    else:
        if list((dest / "evaluation/holdout").glob("*/steps_*/manifest.json")) and any(
                (dest / "evaluation/holdout" / a).exists() for a in ARMS):
            raise ValueError("Missing selection for existing results")
        publish(selection, lock)
    args = SimpleNamespace(run=dest, reference=source, visfly_python=python, geometry_python="/usr/bin/python3")
    for arm in ARMS:
        measure(args, "holdout", arm, FINAL)
    return dest


def main(run, old, python):
    spec = read(run / "setup/protocol.json")
    limits = spec["evaluation"]["holdout"]
    seed = spec["train_seed"]
    if limits != (PLAN["new_holdout"] if seed == 43 else PLAN["conditional_replication"]["fresh_holdout"]):
        raise ValueError("Unexpected holdout seeds")
    frozen = PLAN["references_to_rescore"]
    baseline = load_cohort(run, "holdout", "baseline", FINAL, limits)
    expected = next(e["sha256"] for e in frozen if e["arm"] == "baseline")
    if baseline["summary"]["checkpoint_sha256"] != expected:
        raise ValueError("Wrong historical PPO")
    states = {row["first_observation_sha256"] for row in baseline["rows"].values()}
    if len(states) != 100:
        raise ValueError("Duplicate starts")
    for previous in [old, run.parent / "seed43-continuous"]:
        if previous == run:
            continue
        for path in (previous / "evaluation").glob("*/baseline/*/episodes.csv"):
            import csv
            with path.open() as stream:
                if states.intersection(r["first_observation_sha256"] for r in csv.DictReader(stream)):
                    raise ValueError(f"Previously used starts: {path}")
    sources = {f"continuous{seed}": run}
    sources["resumed42"] = rescore(run, old, [e for e in frozen if e["arm"] in ARMS], python)
    if seed == 42:
        prior = run.parent / "seed43-continuous"
        entries = read(prior / "selection.json")["holdout_weights"]
        sources["continuous43"] = rescore(run, prior, [e for e in entries if e["arm"] in ARMS
                                                        and e["step"] == FINAL], python)
    pairs, cohorts = {}, {}
    for name, directory in sources.items():
        cohorts[name] = [load_cohort(directory, "holdout", a, FINAL, limits) for a in ARMS]
        pairs[name] = compare(*cohorts[name])[0]
    trigger = any(p["strict_success"]["right_minus_left_events"] <= 0 or
                  p["first_peer_contact"]["right_minus_left_events"] >= 0 for p in pairs.values())
    for name, group in cohorts.items():
        for arm, cohort in zip(ARMS, group):
            pairs[f"baseline_to_{name}_{arm}"] = compare(baseline, cohort)[0]
    if seed == 42:
        for i, arm in enumerate(ARMS):
            for left, right in [("resumed42", "continuous42"), ("continuous42", "continuous43")]:
                pairs[f"{left}_to_{right}_{arm}"] = compare(cohorts[left][i], cohorts[right][i])[0]
    publish(run / "references/comparison.json", dict(holdout=limits, pairs=pairs,
            require_continuous42=seed == 43 and trigger))
    print("Continuous 42 needed:", seed == 43 and trigger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("python", type=Path)
    args = parser.parse_args()
    main(args.run.resolve(), args.old.resolve(), args.python)
