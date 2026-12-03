"""Evaluate frozen landing checkpoints in a fresh simulator per seed."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from paper_landing import (
    ARCHIVE, CHECKPOINTS, PROTOCOL, array_sha, load_example, make_eval_env,
    reset_seed, sha, write_json,
)


def low_speed_success(position, speed, rule):
    p = np.asarray(position)
    center = np.asarray(rule["center_xy_m"], dtype=p.dtype)
    half = rule["half_width_m_exclusive"]
    return bool(
        np.all(p[:2] > center - half) and np.all(p[:2] < center + half)
        and p[2] <= p.dtype.type(rule["max_z_m_inclusive"])
        and speed <= np.asarray(speed).dtype.type(rule["max_speed_m_per_s_inclusive"])
    )


def as_numpy(value):
    return np.asarray(value).copy()


def run_episode(env, model, seed, rule):
    obs = reset_seed(env, seed)
    hashes = {key: array_sha(value) for key, value in obs.items()}
    observations = {k: [as_numpy(v[0])] for k, v in obs.items()}
    positions = [as_numpy(env.position[0])]
    velocities = [as_numpy(env.velocity[0])]
    actions, rewards, collisions, bounds, distances = [], [], [], [], []
    running_return = np.float32(0.0)
    with torch.no_grad():
        for step in range(1, env.max_episode_steps + 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, infos = env.step(action, is_test=True)
            for key, frames in observations.items():
                frames.append(as_numpy(obs[key][0]))
            positions.append(as_numpy(env.position[0]))
            velocities.append(as_numpy(env.velocity[0]))
            actions.append(as_numpy(action[0]))
            rewards.append(float(reward[0]))
            running_return = np.float32(running_return + float(reward[0]))
            collisions.append(bool(env.is_collision[0]))
            bounds.append(bool(env.envs._is_out_bounds[0]))
            distances.append(float(env.collision_dis[0]))
            if done[0]:
                break
        else:
            raise RuntimeError(f"Missing terminal flag at the time limit for seed {seed}")

    info = infos[0]
    for key in observations:
        if not np.array_equal(info["terminal_observation"][key], observations[key][-1]):
            raise ValueError(f"Terminal {key} disagrees with last frame for seed {seed}")
    if int(info["episode"]["l"]) != step:
        raise ValueError(f"Terminal step count disagrees for seed {seed}")
    if float(info["episode"]["r"]) != running_return:
        raise ValueError(f"Episode return disagrees for seed {seed}")
    native_success = bool(info["is_success"])
    timeout = bool(info.get("TimeLimit.truncated", False))
    if native_success:
        outcome = "success"
    elif bounds[-1]:
        outcome = "out_of_bounds"
    elif collisions[-1]:
        outcome = "collision"
    elif timeout:
        outcome = "timeout"
    else:
        raise ValueError(f"Unclassified terminal flags for seed {seed}")

    speed = np.linalg.norm(velocities[-1])
    low_speed = low_speed_success(positions[-1], speed, rule)
    if low_speed and not native_success:
        raise ValueError(f"Low-speed success disagrees with native position rule for seed {seed}")
    delta = positions[-1][:2] - np.asarray(rule["center_xy_m"])
    trace = {
        **{k: np.stack(v) for k, v in observations.items()},
        "position": np.stack(positions), "velocity": np.stack(velocities),
        "action": np.stack(actions), "reward": np.asarray(rewards),
        "collision": np.asarray(collisions), "out_of_bounds": np.asarray(bounds),
        "collision_distance": np.asarray(distances),
    }
    for key in ("state", "target", "position", "velocity", "action", "reward", "collision_distance"):
        if not np.isfinite(trace[key]).all():
            raise FloatingPointError(f"Non-finite {key} for seed {seed}")
    masked_pixels = (trace["color"].mean(axis=1) < 70).sum(axis=(1, 2))
    return trace, {
        "seed": seed, "steps": step, "sim_time_s": step * env.envs.dynamics.ctrl_dt,
        "initial_x_m": float(positions[0][0]), "initial_y_m": float(positions[0][1]),
        "initial_z_m": float(positions[0][2]), "final_x_m": float(positions[-1][0]),
        "final_y_m": float(positions[-1][1]), "final_z_m": float(positions[-1][2]),
        "horizontal_error_m": float(np.linalg.norm(delta)), "final_speed_m_s": float(speed),
        "final_vz_m_s": float(velocities[-1][2]), "episode_return": float(running_return),
        "native_outcome": outcome, "native_success": native_success, "low_speed_success": low_speed,
        "terminal_collision": collisions[-1], "terminal_out_of_bounds": bounds[-1], "timeout": timeout,
        "empty_mask_frames": int(np.sum(masked_pixels == 0)),
        "initial_obs_sha256": hashes, "trace_sha256": {k: array_sha(v) for k, v in trace.items()},
    }


def summarize(output, rows, manifest):
    with (output / "episodes.csv").open("w", newline="") as handle:
        fields = [key for key in rows[0] if key not in ("initial_obs_sha256", "trace_sha256", "file_sha256")]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    outcome_names = ("success", "collision", "out_of_bounds", "timeout")
    native = [row for row in rows if row["native_success"]]
    low_speed_count = sum(row["low_speed_success"] for row in rows)
    summary = {
        **manifest, "episodes": len(rows),
        "native_successes": len(native), "low_speed_successes": low_speed_count,
        "outcomes": {name: sum(row["native_outcome"] == name for row in rows) for name in outcome_names},
        "native_successes_with_collision": sum(row["terminal_collision"] for row in native),
        "frames_without_dark_pixels": sum(row["empty_mask_frames"] for row in rows),
        "first_low_speed_success_seed": next((row["seed"] for row in rows if row["low_speed_success"]), None),
        "first_low_speed_failure_seed": next((row["seed"] for row in rows if not row["low_speed_success"]), None),
    }
    for label, sample in (("all", rows), ("native_success", native)):
        for key in ("final_speed_m_s", "horizontal_error_m"):
            stats = np.quantile([row[key] for row in sample], [0, .25, .50, .75, .90, 1]).tolist() if sample else None
            summary[f"{label}_{key}_quantiles_0_25_50_75_90_100"] = stats
    write_json(output / "summary.json", summary)
    print(output.name, "native:", len(native), "low-speed:", low_speed_count, "of", len(rows), flush=True)


def evaluate(rl, checkpoint, output, split, seeds, protocol):
    metadata = json.loads(checkpoint.with_suffix(".json").read_text())
    digest = sha(checkpoint)
    if digest != metadata["sha256"]:
        raise ValueError(f"Weight hash mismatch: {checkpoint}")
    manifest = {
        "split": split, "checkpoint": checkpoint.name, "checkpoint_sha256": digest,
        "agent_steps": metadata["agent_steps"], "seeds_inclusive": list(seeds),
        "deterministic": True, "policy_device": "cpu", "protocol_sha256": sha(PROTOCOL),
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"Results already bound to a different checkpoint or protocol: {output}")
    write_json(manifest_path, manifest)
    model = rl.ppo.load(checkpoint, device="cpu")
    if model.num_timesteps != metadata["agent_steps"]:
        raise ValueError(f"Checkpoint step mismatch: {checkpoint}")
    rows = []
    for seed in range(seeds[0], seeds[1] + 1):
        filename = output / f"seed_{seed}.npz"
        meta_path = filename.with_suffix(".json")
        if filename.is_file() and meta_path.is_file():
            record = json.loads(meta_path.read_text())
            if (record["seed"], record["checkpoint_sha256"], record["file_sha256"]) == (
                seed, digest, sha(filename)
            ):
                rows.append(record)
                continue
        env = make_eval_env(rl)
        try:
            if model.observation_space != env.observation_space or model.action_space != env.action_space:
                raise ValueError("Evaluation spaces differ from checkpoint spaces")
            trace, record = run_episode(env, model, seed, protocol["low_speed"])
        finally:
            env.close()
        with filename.with_suffix(".partial").open("wb") as handle:
            np.savez_compressed(handle, **trace)
        filename.with_suffix(".partial").replace(filename)
        record.update(file_sha256=sha(filename), checkpoint_sha256=digest)
        write_json(meta_path, record)
        rows.append(record)
        if len(rows) % 10 == 0:
            print(split, checkpoint.name, len(rows), flush=True)
    summarize(output, rows, manifest)
    return [row["initial_obs_sha256"] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--interrupted", action="store_true", help="Evaluate available development checkpoints only")
    args = parser.parse_args()
    run = args.run.resolve()
    if not args.smoke and sha(run / "protocol.json") != sha(PROTOCOL):
        raise ValueError("Formal evaluation requires the frozen protocol used by training")
    protocol = json.loads(PROTOCOL.read_text())
    folder = "smoke" if args.smoke else "train"
    training = run / folder
    rl, _ = load_example(args.archive.resolve())
    dest = run / "evaluation"
    if args.smoke:
        training_record = json.loads((training / "complete.json").read_text())
        checkpoint = training / training_record["checkpoint"]
        first = evaluate(rl, checkpoint, dest / "smoke", "smoke", (997, 998), protocol)
        second = evaluate(rl, checkpoint, dest / "smoke_repeat", "smoke_repeat", (997, 998), protocol)
        if first != second:
            raise ValueError("Fresh-scene repeat did not reproduce initial observations")
        for seed in (997, 998):
            left, right = [json.loads((dest / k / f"seed_{seed}.json").read_text())
                           for k in ("smoke", "smoke_repeat")]
            if left["trace_sha256"] != right["trace_sha256"]:
                raise ValueError(f"Deterministic smoke trace diverged for seed {seed}")
        return

    if json.loads((training / "effective.json").read_text())["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("Formal training and evaluation protocol hashes differ")
    if args.interrupted:
        if not (training / "failure.json").is_file() or (training / "complete.json").exists():
            raise ValueError("Interrupted mode requires a failed, incomplete training run")
        last = json.loads((training / "progress.json").read_text())["agent_steps"]
        steps_to_evaluate = [steps for steps in CHECKPOINTS if steps <= last]
    else:
        training_record = json.loads((training / "complete.json").read_text())
        if training_record["agent_steps"] != CHECKPOINTS[-1] or (
            training_record["checkpoint_sha256"] != sha(training / training_record["checkpoint"])
        ):
            raise ValueError("Formal evaluation requires the completed, frozen training checkpoint")
        steps_to_evaluate = CHECKPOINTS
    initial = None
    development_seeds = protocol["development_seeds_inclusive"]
    for steps in steps_to_evaluate:
        checkpoint = training / f"PPO_{steps}.zip"
        hashes = evaluate(rl, checkpoint, dest / "development" / checkpoint.stem,
                          "development", development_seeds, protocol)
        if initial is not None and initial != hashes:
            raise ValueError(f"Development starts differ between 0 and {steps} interactions")
        initial = hashes
    if args.interrupted:
        write_json(dest / "interrupted.json", {
            "development_initial_observations_match": True,
            "checkpoints": list(steps_to_evaluate),
            "episodes": len(steps_to_evaluate) * (development_seeds[1] - development_seeds[0] + 1),
        })
        return
    evaluate(rl, training / training_record["checkpoint"], dest / "holdout", "holdout",
             protocol["holdout_seeds_inclusive"], protocol)
    write_json(dest / "complete.json", {"development_initial_observations_match": True, "episodes": 500})


if __name__ == "__main__":
    main()
