"""Generate and verify displaced-pad layouts from the pinned garage scene."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contact_experiment import run_case, save_case
from contact_landing import make_contact_env, measure_surfaces, reference_action
from paper_landing import ARCHIVE, SCENE, TARGET, load_example, reset_seed, sha, write_json


def create_layout(source, directory, pad_xy):
    from utils.common import std_to_habitat

    scene = json.loads(source.read_text())
    [pad] = [item for item in scene["object_instances"] if item["template_name"] == "frl_apartment_table_01"]
    delta = np.asarray(pad_xy) - np.asarray(TARGET[:2])
    translation, _ = std_to_habitat(torch.tensor([*delta, 0.]), None)
    pad["translation"] = (np.asarray(pad["translation"]) + translation).tolist()
    scene_dir = directory / "datasets/spy_datasets/configs/garage_landing"
    scene_dir.mkdir(parents=True, exist_ok=True)
    path = scene_dir / source.name
    write_json(path, scene)
    layout = {"scene_path": str(scene_dir), "pad_xy": list(pad_xy)}
    write_json(directory / "layout.json", layout)
    write_json(directory / "scene-provenance.json", {"source": str(source), "source_sha256": sha(source),
                                                   "scene": str(path), "scene_sha256": sha(path)})
    return layout


def verify_layout(rl, directory, layout, seeds):
    original = make_contact_env(rl, "shaped")
    try:
        before = reset_seed(original, seeds[0])
        state = before["state"].copy()
        pixels = before["color"].copy()
        center = np.asarray(before["target"]).copy()
    finally:
        original.close()
    env = make_contact_env(rl, "shaped", **layout)
    try:
        moved = reset_seed(env, seeds[0])
        np.testing.assert_array_equal(state, moved["state"])
        if np.array_equal(pixels, moved["color"]) or np.array_equal(center, moved["target"]):
            raise ValueError("Moving the pad did not change both image and measured target center")
        measure_surfaces(env)
        rows = []
        for seed in range(seeds[0], seeds[1] + 1):
            trace, row = run_case(env, seed, lambda simulator, _: reference_action(simulator))
            if not rows:
                row = save_case(directory, trace, row)
            rows.append(row)
    finally:
        env.close()
    result = {"seeds_inclusive": list(seeds), "same_initial_vehicle_state": True, "changed_image_and_target": True,
              "settled": sum(row["contact_success"] for row in rows), "episodes": len(rows), "cases": rows}
    write_json(directory / "preflight.json", result)
    print(f"Reference controller settled {result['settled']}/{result['episodes']} in {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--pad-xy", type=float, nargs=2, required=True)
    parser.add_argument("--check-seeds", type=int, nargs=2, default=(41000, 41011))
    args = parser.parse_args()
    out = args.directory.resolve()
    if not np.isfinite(args.pad_xy).all() or tuple(args.pad_xy) == TARGET[:2]:
        parser.error("give a finite pad center distinct from the nominal one")
    if not 0 <= args.check_seeds[0] <= args.check_seeds[1]:
        parser.error("give an increasing nonnegative seed range")
    rl, provenance = load_example(args.archive.resolve())
    source = Path(provenance["source"]) / "datasets/spy_datasets" / SCENE
    layout = create_layout(source, out, args.pad_xy)
    verify_layout(rl, out, layout, args.check_seeds)


if __name__ == "__main__":
    main()
