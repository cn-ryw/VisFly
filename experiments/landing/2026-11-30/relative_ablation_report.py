"""Verify the matched absolute-position ablation and summarize fixed-start outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from paper_landing import sha
from residual_study_report import paired_difference
from residual_validation import load_scored_episodes, read


ARMS = ("raw", "raw-no-xy")
CONDITIONS = ("nominal", "left", "right")
SEEDS = (51100, 51199)


def training_receipt(study):
    raw, masked = (study / "training" / arm / "seed-0" for arm in ARMS)
    repeat = study / "repeat" / "raw" / "seed-0"
    source_paths = (raw, masked, repeat)
    manifests = [read(path / "manifest.json") for path in source_paths]
    baseline, treatment, replica = manifests
    if [row["mask_absolute_xy"] for row in manifests] != [False, True, False]:
        raise ValueError("Expected one masked model and two unmasked fits")
    common = [{k: v for k, v in row.items() if k not in ("protocol", "mask_absolute_xy")} for row in manifests]
    protocols = [{k: v for k, v in row["protocol"].items() if k != "layouts"} for row in manifests]
    if (not baseline["deterministic"] or baseline["device"] != "cpu" or common[0] != common[1] or common[0] != common[2]
            or baseline["protocol"] != treatment["protocol"] or protocols[0] != protocols[2]):
        raise ValueError("The ablation fits used different initialization or training settings")
    corpus = Path(baseline["reference_directory"]) / "corpus.npz"
    if sha(corpus) != baseline["corpus_sha256"]:
        raise ValueError("Shared demonstration corpus digest differs from the manifests")
    fits = [read(path / "rounds.json") for path in source_paths]
    if any([row["round"] for row in fit] != list(range(9)) for fit in fits):
        raise ValueError("Expected warm start and eight training rounds for each fit")
    for number, rows in enumerate(zip(*fits)):
        paths = [path / row["checkpoint"] for path, row in zip(source_paths, rows)]
        for path, row in zip(paths, rows):
            expected_budget = (4_608 * number, 768 + 256 * number)
            if (row["policy_interactions"], row["optimizer_updates"]) != expected_budget or sha(path) != row["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint budget or digest mismatch: {path}")
        if number:
            for field in ("teacher_share", "start_seed", "layout"):
                if rows[0][field] != rows[1][field] or rows[0][field] != rows[2][field]:
                    raise ValueError(f"Round {number} uses different settings for {field}")
        original, repeated = (torch.load(paths[i], map_location="cpu", weights_only=True) for i in (0, 2))
        if original.keys() != repeated.keys() or any(not torch.equal(value, repeated[key]) for key, value in original.items()):
            raise ValueError(f"Unmasked control does not reproduce at round {number}")
    return baseline, fits[:2]


def evaluate(study, observed):
    training, checkpoints = training_receipt(study)
    pairs = {}
    for number in range(9):
        for condition in CONDITIONS:
            folders = [study / "development" / arm / f"round-{number}" / condition for arm in ARMS]
            if observed and any(not (path / "summary.json").is_file() for path in folders):
                continue
            summaries = [read(path / "summary.json") for path in folders]
            if summaries[0]["layout"] != summaries[1]["layout"]:
                raise ValueError(f"Evaluation layouts differ at round {number}, {condition}")
            per_arm = []
            for i, (path, summary) in enumerate(zip(folders, summaries)):
                checkpoint = checkpoints[i][number]
                if (summary["round"], summary["policy_interactions"], summary.get("mask_absolute_xy", False)) != (
                        number, checkpoint["policy_interactions"], i == 1):
                    raise ValueError(f"Evaluation settings differ from the training manifest: {path}")
                rows = load_scored_episodes([path], checkpoint["checkpoint_sha256"], SEEDS)
                if Counter(row["outcome"] for row in rows) != summary["outcomes"]:
                    raise ValueError(f"Per-episode outcomes differ from the summary: {path}")
                per_arm.append(rows)
            original, masked = per_arm
            counts = {arm: sum(row["contact_success"] for row in rows) for arm, rows in zip(ARMS, per_arm)}
            case_speeds = [[row["first_contact_speed_m_s"] for row in rows if row["first_contact_speed_m_s"] is not None]
                           for rows in per_arm]
            pairs.setdefault(number, {})[condition] = {
                "episodes": len(original), "settled": counts,
                "outcomes": {arm: summary["outcomes"] for arm, summary in zip(ARMS, summaries)},
                "p95_first_contact_speed_m_s": {arm: float(np.quantile(speeds, .95)) if speeds else None
                                                for arm, speeds in zip(ARMS, case_speeds)},
                **paired_difference(masked, original, native=False),
            }
    complete = sum(map(len, pairs.values())) == 9 * len(CONDITIONS)
    best = {}
    if complete:
        for arm in ARMS:
            per_round = {n: [groups[c]["settled"][arm] for c in CONDITIONS] for n, groups in pairs.items()}
            selected = max(per_round, key=lambda n: (min(per_round[n]), sum(per_round[n]), -n))
            best[arm] = {"round": selected, "settled_by_condition": dict(zip(CONDITIONS, per_round[selected]))}
    return {"complete": complete, "training_seed": training["training_seed"], "device": training["device"],
            "control_repeat_tensors_matched_at_all_nine_checkpoints": True,
            "shared_demonstration_sha256": training["corpus_sha256"], "seeds_inclusive": SEEDS,
            "results_by_round": pairs, "selected_by_development_set": best}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--observed", action="store_true", help="Report paired conditions available during evaluation")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.study, args.observed), indent=2))


if __name__ == "__main__":
    main()
