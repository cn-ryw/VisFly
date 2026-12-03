"""Validate the relative pad estimate at known poses in the pinned renderer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from contact_landing import PAD_HEIGHT, make_contact_env, measure_surfaces
from paper_landing import ARCHIVE, SCENE, TARGET, load_example, reset_seed, sha, write_json
from vision_target import CameraCalibration, rotation_from_state


POSES = {
    "level": ((2., 0., 1.5), (0., 0., 0.)),
    "yaw": ((2., 0., 1.5), (0., 0., 45.)),
    "pitch_roll": ((2., 0., 1.5), (8., -10., 0.)),
    "low": ((2., 0., .85), (0., 0., 0.)),
    "high": ((2., 0., 1.8), (0., 0., 0.)),
    "clipped": ((2., 0., .11), (0., 0., 0.)),
}


def verify(rl, layout):
    env = make_contact_env(rl, "shaped", **layout)
    try:
        reset_seed(env, 51000)
        measure_surfaces(env)
        camera = CameraCalibration.from_sensor(env.envs.sceneManager.agents[0][0]._sensors["color"])
        results = {}
        for name, (position, attitude) in POSES.items():
            xyzw = Rotation.from_euler("xyz", attitude, degrees=True).as_quat()
            env.envs.reset_agents(state=(
                torch.tensor([position], dtype=torch.float32),
                torch.as_tensor(np.roll(xyzw, 1)[None], dtype=torch.float32),
                torch.zeros((1, 3)), torch.zeros((1, 3)),
            ))
            obs = env.get_observation()
            state = obs["state"][0]
            rgb = obs["color"][0]
            rotation = rotation_from_state(state)
            detection = camera.detect(rgb, state[2], rotation, PAD_HEIGHT)
            truth = np.asarray(env.pad_xy) - state[:2]
            estimate = detection.offset_xy
            results[name] = {
                "truth_xy_m": truth.tolist(), "estimate_xy_m": estimate.tolist() if estimate is not None else None,
                "error_m": None if estimate is None else float(np.linalg.norm(truth - estimate)),
                "target_pixel_area": detection.area_pixels, "touches_border": detection.touches_border,
            }
            if name == "level":
                missing = camera.detect(np.full_like(rgb, 255), state[2], rotation, PAD_HEIGHT)
                results["no_target"] = {"estimate_xy_m": missing.offset_xy, "target_pixel_area": missing.area_pixels}
        return results
    finally:
        env.close()


def main():
    from landing_layouts import create_layout

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rl, provenance = load_example(args.archive.resolve())
    source = Path(provenance["source"]) / "datasets/spy_datasets" / SCENE
    offsets = {"nominal": (0., 0.), "left": (0., .3), "right": (0., -.3),
               "forward": (.3, 0.), "back": (-.3, 0.)}
    results = {}
    failures = []
    for name, delta in offsets.items():
        layout = {} if name == "nominal" else create_layout(source, out / "layouts" / name, np.asarray(TARGET[:2]) + delta)
        rows = verify(rl, layout)
        results[name] = rows
        for pose, row in rows.items():
            if pose in ("clipped", "no_target"):
                if row["estimate_xy_m"] is not None:
                    failures.append([name, pose, "invalid frame accepted"])
            elif row["error_m"] is None or row["error_m"] >= .04:
                failures.append([name, pose, "missing estimate or error at least 4 cm"])
    write_json(out / "calibration.json", {
        "runtime": provenance, "poses": POSES, "pad_offsets_m": offsets, "results": results, "failures": failures,
        "projection_source_sha256": sha(Path(__file__).with_name("vision_target.py")),
    })
    if failures:
        raise ValueError(f"Calibration failed for {failures}")
    print(f"Calibration passed for {len(offsets)} layouts and {len(POSES)} poses", flush=True)


if __name__ == "__main__":
    main()
