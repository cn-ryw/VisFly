"""Score a frozen pilot actor against the shared contact development protocol."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

import torch

from contact_experiment import run_case, save_case
from contact_landing import make_contact_env, measure_surfaces
from paper_landing import ARCHIVE, load_example, reset_seed, sha, write_json
from relative_policy import LandingActor, LandingInputs


def score(rl, output, run, round_number, layout, seeds):
    settings = json.loads((run / "manifest.json").read_text())
    checkpoint = next(row for row in json.loads((run / "rounds.json").read_text()) if row["round"] == round_number)
    path = run / checkpoint["checkpoint"]
    digest = sha(path)
    if digest != checkpoint["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint fingerprint mismatch: {path}")
    identity = {"checkpoint": str(path), "checkpoint_sha256": digest, "round": round_number,
                "variant": settings["variant"], "training_seed": settings["training_seed"],
                "policy_interactions": checkpoint["policy_interactions"],
                "seeds_inclusive": list(seeds), "layout": layout,
                "source_sha256": sha(Path(__file__))}
    if settings.get("mask_absolute_xy"):
        identity["mask_absolute_xy"] = True
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError(f"Evaluation output is already bound to a different trial: {output}")
    write_json(manifest, identity)
    if (output / "summary.json").exists():
        return
    model = LandingActor(settings["variant"], mask_absolute_xy=settings.get("mask_absolute_xy", False))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    rows = []
    retained = set()
    env = make_contact_env(rl, "shaped", **layout)
    try:
        reset_seed(env, seeds[0])
        measure_surfaces(env)
        for seed in range(seeds[0], seeds[1] + 1):
            path = output / f"seed_{seed}.json"
            if path.exists():
                row = json.loads(path.read_text())
                if "file_sha256" in row:
                    if sha(path.with_suffix(".npz")) != row["file_sha256"]:
                        raise ValueError(f"Trace fingerprint mismatch: {path}")
                    retained.add(row["outcome"])
            else:
                encode = LandingInputs(env, model.variant)
                trace, row = run_case(env, seed, lambda _, obs: model.predict(encode(obs)))
                if row["outcome"] in retained:
                    write_json(path, row)
                else:
                    row = save_case(output, trace, row)
                    retained.add(row["outcome"])
            rows.append(row)
    finally:
        env.close()
    outcomes = dict(Counter(row["outcome"] for row in rows))
    summary = {**identity, "episodes": len(rows), "settled": outcomes.get("settled", 0), "outcomes": outcomes,
               "outside_episodes": sum(row["start_outside"] for row in rows),
               "outside_settled": sum(row["start_outside"] and row["contact_success"] for row in rows)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--seeds", type=int, nargs=2, default=(51100, 51199))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if not 0 <= args.seeds[0] <= args.seeds[1]:
        parser.error("give an increasing nonnegative seed range")
    layout = json.loads(args.layout.read_text()) if args.layout else {}
    output, run = args.output.resolve(), args.run.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rl, _ = load_example(args.archive.resolve())
    with (output / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        score(rl, output, run, args.round, layout, args.seeds)


if __name__ == "__main__":
    main()
