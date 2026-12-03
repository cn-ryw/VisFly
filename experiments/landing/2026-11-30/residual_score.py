"""Evaluate frozen landing policies and the analytical reference on fixed seeds."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
import torch

from contact_experiment import run_case, save_case
from contact_landing import make_contact_env, measure_surfaces
from evaluate import run_episode
from paper_landing import ARCHIVE, CHECKPOINTS, PROTOCOL, load_example, make_eval_env, reset_seed, sha, write_json
from residual_landing import BrakingActor, BrakingGuidance, reference_fraction
from visual_servo import VisualLanding


FIXED_DESCENT_SCALE = .5


class Trial:
    def __init__(self, env, model):
        self.guidance = BrakingGuidance(env)
        self.model = model
        self.thrust_correction = []
        self.target_available = []

    def predict(self, obs, deterministic=True):
        batch = self.guidance(obs)
        fraction = (
            reference_fraction(batch.features, batch.rotations)
            if self.model is None else self.model.predict(batch.features)
        )
        action = batch.apply(fraction)
        self.thrust_correction.append(float(action[0, 0] - batch.controls[0, 0]))
        self.target_available.append(bool(batch.features[0, 13]))
        return action, None


class FixedVisualTrial:
    def __init__(self, env):
        self.env = env
        self.controller = VisualLanding(env, descent_scale=FIXED_DESCENT_SCALE)

    def predict(self, obs, deterministic=True):
        return self.controller(self.env, obs), None


def verified_ppo_checkpoint(training, steps):
    if steps not in CHECKPOINTS:
        raise ValueError(f"PPO steps are not a frozen checkpoint: {steps}")
    complete = json.loads((training / "complete.json").read_text())
    if complete["agent_steps"] != CHECKPOINTS[-1]:
        raise ValueError(f"PPO control did not finish the shared training budget: {training}")
    if steps == CHECKPOINTS[-1]:
        path = training / complete["checkpoint"]
        expected = complete["checkpoint_sha256"]
    else:
        path = training / f"PPO_{steps}.zip"
        record = json.loads(path.with_suffix(".json").read_text())
        if record["agent_steps"] != steps:
            raise ValueError(f"PPO checkpoint ledger differs from the requested steps: {path}")
        expected = record["sha256"]
    digest = sha(path)
    if digest != expected:
        raise ValueError(f"PPO checkpoint fingerprint differs from its ledger: {path}")
    return path, digest


def score(rl, runtime, output, checkpoint, mode, layout, seeds, *, ppo_training=None,
          ppo_steps=CHECKPOINTS[-1], fixed_braking=False):
    actor, control = None, None
    identity = {"runtime": runtime, "mode": mode, "layout": layout, "seeds_inclusive": list(seeds)}
    identity["sources"] = {name: sha(Path(__file__).with_name(name)) for name in (
        "residual_score.py", "residual_landing.py", "visual_servo.py", "relative_policy.py",
        "vision_target.py", "contact_landing.py", "contact_physics.py", "evaluate.py", PROTOCOL.name,
    )}
    if checkpoint is not None:
        metadata = json.loads(checkpoint.with_suffix(".json").read_text())
        digest = sha(checkpoint)
        if digest != metadata["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint differs from its recorded fingerprint: {checkpoint}")
        identity.update(checkpoint=str(checkpoint), checkpoint_sha256=digest,
                        policy_interactions=metadata["policy_interactions"], training_seed=metadata["training_seed"])
        actor = BrakingActor()
        actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        actor.eval()
    if ppo_training is not None:
        path, digest = verified_ppo_checkpoint(ppo_training, ppo_steps)
        control = rl.ppo.load(path, device="cpu")
        if control.num_timesteps != ppo_steps:
            raise ValueError(f"PPO checkpoint has a different number of training steps: {path}")
        identity.update(checkpoint=str(path), checkpoint_sha256=digest,
                        policy_interactions=ppo_steps, controller="ppo")
    if fixed_braking:
        identity.update(controller="fixed_visual_braking", descent_scale=FIXED_DESCENT_SCALE, policy_interactions=0)
    if layout:
        identity["scene_sha256"] = {
            str(path): sha(path) for path in Path(layout["scene_path"]).glob("*.scene_instance.json")
        }
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Output is registered to another evaluation protocol")
    write_json(manifest, identity)

    native = mode == "native"
    env = make_eval_env(rl) if native else make_contact_env(rl, "shaped", **layout)
    low_speed_rule = json.loads(PROTOCOL.read_text())["low_speed"]
    rows, retained = [], set()
    try:
        reset_seed(env, seeds[0])
        if not native:
            measure_surfaces(env)
        for seed in range(seeds[0], seeds[1] + 1):
            record = output / f"seed_{seed}.json"
            if record.exists():
                row = json.loads(record.read_text())
                if "file_sha256" in row:
                    if sha(record.with_suffix(".npz")) != row["file_sha256"]:
                        raise ValueError(f"Retained trace fingerprint mismatch: {record}")
                    retained.add(row["native_outcome" if native else "outcome"])
                rows.append(row)
                continue

            if fixed_braking:
                policy = FixedVisualTrial(env)
            else:
                policy = Trial(env, actor) if control is None else control
            if native:
                trace, row = run_episode(env, policy, seed, low_speed_rule)
                origin = np.array([row["initial_x_m"], row["initial_y_m"]])
                row["start_outside"] = bool((np.abs(origin - low_speed_rule["center_xy_m"]) >= .25).any())
                outcome = row["native_outcome"]
            else:
                trace, row = run_case(env, seed, lambda _, obs: policy.predict(obs, deterministic=True)[0])
                outcome = row["outcome"]
                if row["contact_success"]:
                    row["settle_margin_s"] = (env.max_episode_steps - row["steps"]) * env.envs.dynamics.ctrl_dt
            if isinstance(policy, Trial):
                correction = np.array(policy.thrust_correction)
                row.update(correction_steps=int(np.count_nonzero(correction > 1.e-6)),
                           maximum_thrust_correction=float(correction.max()),
                           target_available_on_first_step=policy.target_available[0])
            if outcome in retained:
                write_json(record, row)
            else:
                if isinstance(policy, Trial):
                    trace.update(thrust_correction=correction, target_available=np.asarray(policy.target_available))
                row = save_case(output, trace, row, identity.get("checkpoint_sha256"))
                retained.add(outcome)
            rows.append(row)
    finally:
        env.close()

    success_key = "native_success" if native else "contact_success"
    outcome_key = "native_outcome" if native else "outcome"
    count = len(rows)
    successes = sum(row[success_key] for row in rows)
    summary = {**identity, "episodes": count, "successes": successes,
               "one_sided_95_percent_lower": float(beta.ppf(.05, successes, count - successes + 1)) if successes else 0.,
               "outside_episodes": sum(row["start_outside"] for row in rows),
               "outside_successes": sum(row["start_outside"] and row[success_key] for row in rows),
               "outcomes": dict(Counter(row[outcome_key] for row in rows)),
               "evaluation_interactions": sum(row["steps"] for row in rows)}
    if "correction_steps" in rows[0]:
        summary.update(episodes_with_correction=sum(bool(row["correction_steps"]) for row in rows),
                       first_observation_valid=sum(row["target_available_on_first_step"] for row in rows))
    for key in ("first_contact_speed_m_s", "settle_margin_s", "maximum_thrust_correction"):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            summary[f"median_{key}"] = float(np.median(values))
            summary[f"p95_{key}"] = float(np.quantile(values, .95))
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--reference", action="store_true")
    source.add_argument("--ppo-training", type=Path)
    source.add_argument("--fixed-braking", action="store_true")
    parser.add_argument("--ppo-steps", type=int, choices=CHECKPOINTS)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--seeds", type=int, nargs=2, required=True)
    args = parser.parse_args()
    if not 0 <= args.seeds[0] <= args.seeds[1]:
        parser.error("give an increasing nonnegative seed range")
    if args.native and args.layout is not None:
        parser.error("the native environment uses the original layout")
    if args.ppo_steps is not None and args.ppo_training is None:
        parser.error("--ppo-steps requires --ppo-training")
    output = args.output.resolve()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    ppo_training = args.ppo_training.resolve() if args.ppo_training else None
    layout = json.loads(args.layout.read_text()) if args.layout else {}
    output.mkdir(parents=True, exist_ok=True)
    rl, runtime = load_example(args.archive.resolve())
    with (output / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        score(rl, runtime, output, checkpoint, "native" if args.native else "contact", layout, args.seeds,
              ppo_training=ppo_training, ppo_steps=CHECKPOINTS[-1] if args.ppo_steps is None else args.ppo_steps,
              fixed_braking=args.fixed_braking)


if __name__ == "__main__":
    main()
