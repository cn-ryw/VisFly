"""Locate first contacts with the floor and peer drones relative to the opening."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def measure(folder, pairs):
    summary = json.loads((folder / "summary.json").read_text())
    rows = []
    for episode in json.loads((folder / "geometry.json").read_text()):
        first = episode["first_contact"]
        if not first:
            continue
        seed = episode["seed"]
        sample = first["sample"]
        with np.load(folder / f"seed_{seed}.npz", allow_pickle=False) as data:
            xyz = data["substep_xyz"].astype(float)
        wall = episode["aperture_x_ylo_yhi_zlo_zhi_m"][0]
        for hit in first["details"]:
            if not hit["object"].startswith("drone_"):
                continue
            a, b = np.array(hit["drones"]) - 1
            delta = xyz[sample-1:sample+1, a] - xyz[sample-1:sample+1, b]
            velocity = delta[1] - delta[0]
            # First root of |delta[0] + fraction * velocity|² = (0.20 m)².
            u = velocity @ velocity
            v = delta[0] @ velocity
            w = delta[0] @ delta[0] - .2**2
            assert sample > 0 and w > -1e-9 and u > 0 and v*v >= u*w
            fraction = (-v - np.sqrt(v*v - u*w)) / u
            assert -1e-7 <= fraction <= 1 + 1e-7
            coords = xyz[sample-1] + fraction * (xyz[sample] - xyz[sample-1])
            assert abs(np.linalg.norm(coords[a]-coords[b]) - .2) < 1e-8
            x = float((coords[a, 0] + coords[b, 0]) / 2)
            pairs.append(dict(split=summary["split"], arm=summary["arm"], agent_steps=summary["agent_steps"],
                              seed=seed, pair=hit["object"], step=first["step"], substep=first["substep"],
                              midpoint_x_m=x, before_opening=int(x < wall), min_peer_m=episode["min_peer_m"]))
        ids = sorted({drone for hit in first["details"] if hit["object"] == "stage_Plane"
                      for drone in hit["drones"]})
        for drone in ids:
            i = drone - 1
            z0, z1 = xyz[sample-1:sample+1, i, 2]
            # The stage floor is z=0. Find where the 10 cm body crosses the plane.
            assert z0 >= .1 - 1e-9 and z1 < .1 and sample > 0, (seed, sample, z0, z1)
            fraction = (.1 - z0) / (z1 - z0)
            at_hit = xyz[sample-1] + fraction * (xyz[sample] - xyz[sample-1])
            x = float(at_hit[i, 0])
            phase = "before_opening" if x < wall else "between_opening_and_goal" if x <= 10 else "past_goal"
            rows.append(dict(split=summary["split"], arm=summary["arm"], agent_steps=summary["agent_steps"],
                             seed=seed, drone=drone, step=first["step"], substep=first["substep"],
                             phase=phase, x_m=x, z_at_substep_end_m=float(z1),
                             all_past_opening=int((at_hit[:, 0] >= wall).all()),
                             teammates_past_goal=int((np.delete(at_hit[:, 0], i) > 10).sum()),
                             min_peer_m=episode["min_peer_m"], execution_outcome=episode["native_outcome"]))
    return rows


def main(run):
    rows, pairs = [], []
    for path in sorted((run / "evaluation").glob("*/*/steps_*/summary.json")):
        group = measure(path.parent, pairs)
        if group:
            teams = {}
            for row in group:
                teams.setdefault(row["seed"], []).append(row)
            print(path.parent.relative_to(run), len(teams), "teams, by drone", Counter(r["phase"] for r in group),
                  "teams all past opening", sum(all(r["all_past_opening"] for r in hits) for hits in teams.values()),
                  "execution successes", sum(hits[0]["execution_outcome"] == "success" for hits in teams.values()))
            rows.extend(group)
    for subject, records in (("ground", rows), ("peer", pairs)):
        if not records:
            continue
        target = run / f"evaluation/{subject}-contacts.csv"
        with target.with_suffix(".partial").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        target.with_suffix(".partial").replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run.resolve())
