"""Train and evaluate the contact variants using the pinned VisFly runtime."""
import argparse
from collections import Counter, deque
import csv
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from contact_landing import VARIANTS, landing_class, make_contact_env, measure_surfaces, reference_action
from contact_physics import IMPACT_LIMIT, SETTLE_SECONDS
from paper_landing import ARCHIVE, BUDGET, STEPS, array_sha, load_example, reset_seed, sha, write_json
from train import TrainingRecord


PROTOCOL = Path(__file__).resolve().with_name("contact_protocol.json")
ORIGINAL = "original"


class ContactTrainingRecord(TrainingRecord):
    def __init__(self, output, budget, curve, seed):
        super().__init__(output, budget, curve, seed=seed, protocol=PROTOCOL)
        self.outcomes = Counter()
        self.commands = self.low_thrust = 0
        self.raw_thrust_windows = deque(maxlen=10_000)
        self.impact_window = deque(maxlen=100)

    def _on_step(self):
        super()._on_step()
        actions = np.asarray(self.locals["actions"])
        at_minimum = actions[:, 0] <= -1
        self.commands += len(actions)
        self.low_thrust += int(at_minimum.sum())
        self.raw_thrust_windows.extend(at_minimum.tolist())
        for index in np.flatnonzero(self.locals["dones"]):
            result = self.locals["infos"][index].get("landing")
            if result:
                self.outcomes[result["outcome"]] += 1
                if result["first_contact_speed_m_s"] is not None:
                    self.impact_window.append(result["first_contact_speed_m_s"])
        return True

    def record_update(self):
        before = self.last_steps
        super().record_update()
        if self.last_steps != before:
            write_json(self.output / "contact-progress.json", {
                "agent_steps": self.last_steps, "outcomes": dict(self.outcomes),
                "minimum_thrust_share": self.low_thrust / self.commands,
                "minimum_thrust_share_last_10000": float(np.mean(self.raw_thrust_windows)),
                "median_recent_impact_m_s": float(np.median(self.impact_window)) if self.impact_window else None,
            })


def train(rl, provenance, output, variant, seed, budget, demo, protocol):
    output.mkdir(parents=True)
    write_json(output / "provenance.json", provenance)
    rl.training_params["learning_step"] = budget
    rl.save_folder = str(output) + os.sep
    model_class, original_env = rl.ppo, rl.LandingEnv
    original_init, original_learn = model_class.__init__, model_class.learn
    env_class = original_env if variant == ORIGINAL else landing_class(original_env, variant)
    models = []
    environments = []

    def create_env(**kwargs):
        env = env_class(**kwargs)
        environments.append(env)
        return env

    def model_init(model, *args, **kwargs):
        kwargs["seed"] = seed
        original_init(model, *args, **kwargs)

    with (output / "training.csv").open("x", newline="") as curve:
        record = ContactTrainingRecord(output, budget, curve, seed)

        def learn(model, total_timesteps):
            models.append(model)
            model.policy_save_path = str(output / "official_final")
            if demo is not None:
                initialize_from_demo(model, demo, protocol, seed, output)
            return original_learn(model, total_timesteps, callback=record)

        write_json(output / "experiment.json", {
            "variant": variant, "seed": seed, "budget": budget,
            "protocol_sha256": sha(PROTOCOL),
            "demonstration_file": str(demo) if demo is not None else None,
        })
        try:
            with (
                patch.object(rl, "LandingEnv", create_env),
                patch.object(model_class, "__init__", model_init),
                patch.object(model_class, "learn", learn),
            ):
                rl.main()
        finally:
            for env in environments:
                env.close()
    model, = models
    checkpoint = output / f"PPO_{record.final}.zip"
    restored = model_class.load(checkpoint, device="cpu")
    if (model.num_timesteps != record.final or restored.num_timesteps != record.final
            or restored._n_updates != model._n_updates or not restored.policy.optimizer.state):
        raise ValueError("Reloaded checkpoint failed state and Adam verification")
    write_json(output / "complete.json", {
        "agent_steps": record.final, "optimization_epochs": model._n_updates,
        "checkpoint": checkpoint.name, "checkpoint_sha256": sha(checkpoint),
        "verified_automatic_resets": record.resets,
    })


def initialize_from_demo(model, path, protocol, seed, output):
    with np.load(path) as dataset:
        obs = {name: dataset[name] for name in ("state", "color", "target")}
        actions = dataset["action"]
    size = len(actions)
    if not size or any(len(values) != size for values in obs.values()):
        raise ValueError("Misaligned demonstration observations and actions")
    generator = np.random.default_rng(seed)
    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=protocol["demo_lr"])
    policy.set_training_mode(True)
    split = int(0.9 * size)
    loss_history = []
    for _ in range(protocol["demo_epochs"]):
        indices = generator.permutation(split)
        scores = []
        for start in range(0, split, protocol["demo_batch_size"]):
            batch = indices[start:start + protocol["demo_batch_size"]]
            inputs, _ = policy.obs_to_tensor({k: v[batch] for k, v in obs.items()})
            target = torch.as_tensor(actions[batch], device=model.device)
            mean = policy.get_distribution(inputs).distribution.mean
            loss = (mean - target).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scores.append(loss.item())
        loss_history.append(float(np.mean(scores)))
    with torch.no_grad():
        policy.log_std.fill_(math.log(protocol["demo_policy_std"]))
        inputs, _ = policy.obs_to_tensor({k: v[split:split+256] for k, v in obs.items()})
        expected = torch.as_tensor(actions[split:split+256], device=model.device)
        validation_loss = float((policy.get_distribution(inputs).distribution.mean - expected).square().mean())
    if not all(np.isfinite(loss_history + [validation_loss])):
        raise ValueError("Demonstration initialization generated non-finite losses")
    write_json(output / "demonstration.json", {
        "sha256": sha(path), "samples": size, "epoch_mse": loss_history,
        "validation_mse": validation_loss, "initial_policy_std": protocol["demo_policy_std"],
    })


def run_case(env, seed, act, start=None):
    obs = reset_seed(env, seed)
    if start is not None:
        env.envs.reset_agents(state=(
            torch.tensor([start], dtype=torch.float32), torch.tensor([[1., 0., 0., 0.]]),
            torch.zeros((1, 3)), torch.zeros((1, 3)),
        ))
        obs = env.get_observation()
    frames = {name: [np.asarray(obs[name][0]).copy()] for name in ("state", "color", "target")}
    initial = env.position.numpy()[0].copy()
    commands, rewards, support_counts, support_forces, settle_times = [], [], [], [], []
    first_native_step = None
    goal = np.asarray(env.pad_xy)
    for _ in range(STEPS):
        command = act(env, obs)
        obs, reward, done, infos = env.step(command, is_test=True)
        for name, samples in frames.items():
            samples.append(np.asarray(obs[name][0]).copy())
        commands.append(np.asarray(command[0]).copy())
        rewards.append(float(reward[0]))
        flight = env.envs.dynamics
        support_counts.append(flight.support[0].sum())
        support_forces.append(flight.support_force[0])
        settle_times.append(flight.settle[0] * flight.dt)
        p = env.position.numpy()[0]
        if first_native_step is None and p[2] <= .15 and np.all(abs(p[:2] - goal) < .25):
            first_native_step = len(commands)
        if done[0]:
            break
    else:
        raise RuntimeError("No episode termination at the frozen horizon")
    info = infos[0]
    contact = info["landing"]
    success = bool(info["is_success"])
    if success != (contact["outcome"] == "settled"):
        raise ValueError("Inconsistent contact outcome")
    if success and not (contact["first_contact_speed_m_s"] <= IMPACT_LIMIT and
                        contact["settled_time_s"] >= SETTLE_SECONDS):
        raise ValueError("Success did not meet the frozen contact requirements")
    for name in frames:
        if not np.array_equal(frames[name][-1], np.asarray(info["terminal_observation"][name])):
            raise ValueError("Terminal observation mismatch")
    trace = {k: np.stack(v) for k, v in frames.items()}
    trace.update(action=np.stack(commands), reward=np.array(rewards),
                 position=trace["state"][:, :3].copy(), velocity=trace["state"][:, 7:10].copy(),
                 support_count=np.array(support_counts), support_force_n=np.array(support_forces),
                 settle_time_s=np.array(settle_times))
    if not all(np.isfinite(value).all() for value in trace.values()):
        raise ValueError("Non-finite observation, action or reward")
    return trace, {
        "seed": seed, "steps": len(commands),
        "start_x_m": float(initial[0]), "start_y_m": float(initial[1]), "start_z_m": float(initial[2]),
        "start_outside": bool(np.any(abs(initial[:2] - goal) >= .25)),
        "initial_obs_sha256": {name: array_sha(values[0]) for name, values in frames.items()},
        "position_gate_reached": first_native_step is not None, "position_gate_step": first_native_step,
        "contact_success": success, "episode_return": sum(rewards), **contact,
    }


def save_case(output, trace, result, identity=None):
    path = output / f"seed_{result['seed']}.npz"
    temp = path.with_suffix(".partial")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **trace)
    temp.replace(path)
    record = {**result, "file_sha256": sha(path)}
    if identity:
        record.update(checkpoint_sha256=identity)
    write_json(path.with_suffix(".json"), record)
    return record


def preflight(rl, output):
    from envs.dynamics import Dynamics
    from contact_landing import ContactFlight

    output.mkdir(parents=True, exist_ok=True)
    env = make_contact_env(rl, "shaped")
    results = []
    try:
        reset_seed(env, 43)
        measure_surfaces(env)
        baseline, contact = Dynamics(num=2), ContactFlight(Dynamics(num=2))
        start = torch.tensor([[2., 0., 3.], [1.8, -.1, 3.]])
        baseline.reset(pos=start.clone())
        contact.reset(pos=start.clone())
        action = torch.tensor([[.05, .02, .04, .02], [0., -.02, .06, .04]])
        airborne_error = 0.
        for _ in range(5):
            expected, measured = baseline.step(action), contact.step(action)
            airborne_error = max(airborne_error, float((expected - measured).abs().max()))
            torch.testing.assert_close(expected, measured, atol=1e-6, rtol=0)

        starts = [(2., 0., 1.5), (1.62, 0., 1.5), (2.38, 0., 1.5), (2., -.38, 1.5), (2., .38, 1.5)]
        for seed, start in enumerate(starts, 4300):
            trace, result = run_case(env, seed, lambda e, _: reference_action(e), start=start)
            if not result["contact_success"]:
                raise RuntimeError(f"Reference failed fixed start {start}: {result}")
            results.append(save_case(output, trace, result))
        hard = lambda _env, _obs: np.array([[-1., 0., 0., 0.]], dtype=np.float32)
        for seed, position, expected in (
            (4305, (2., 0., 1.5), "hard_impact"), (4306, (2.38, 0., 1.5), "outside_pad"),
        ):
            trace, result = run_case(env, seed, hard, start=position)
            if result["outcome"] != expected:
                raise RuntimeError(f"Expected {expected}: {result}")
            results.append(save_case(output, trace, result))
    finally:
        env.close()

    # Verify that contact history can be reset for one aircraft without changing its peers.
    flight = ContactFlight(Dynamics(num=2))
    flight.reset()
    flight.support[:] = True
    flight.settle[:] = 25
    flight.first_speed[:] = .12
    flight.reset(indices=torch.tensor([1]))
    if flight.support[1].any() or flight.settle[1] or not np.isnan(flight.first_speed[1]):
        raise ValueError("Partial reset leaked previous contact")
    if not flight.support[0].all() or flight.settle[0] != 25 or flight.first_speed[0] != .12:
        raise ValueError("Partial reset modified another agent")
    write_json(output / "complete.json", {
        "airborne_max_absolute_state_difference": airborne_error, "reset_isolation": True, "cases": results,
    })


def evaluate(rl, checkpoint, output, split, protocol):
    output.mkdir(parents=True, exist_ok=True)
    seeds = protocol[f"{split}_seeds_inclusive"]
    digest = sha(checkpoint)
    metadata = json.loads(checkpoint.with_suffix(".json").read_text())
    if digest != metadata["sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    identity = {
        "split": split, "seeds_inclusive": seeds, "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest, "agent_steps": metadata["agent_steps"],
        "protocol_sha256": sha(PROTOCOL),
    }
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Evaluation output is already bound to a different checkpoint or split")
    write_json(manifest, identity)
    model = rl.ppo.load(checkpoint, device="cpu")
    if model.num_timesteps != identity["agent_steps"]:
        raise ValueError("Checkpoint interaction count mismatch")
    results = []
    for seed in range(seeds[0], seeds[1] + 1):
        trace_path = output / f"seed_{seed}.npz"
        record_path = trace_path.with_suffix(".json")
        if record_path.exists() and trace_path.exists():
            row = json.loads(record_path.read_text())
            if row["checkpoint_sha256"] == digest and row["file_sha256"] == sha(trace_path):
                results.append(row)
                continue
        env = make_contact_env(rl, "shaped")
        try:
            trace, row = run_case(env, seed, lambda _, obs: model.predict(obs, deterministic=True)[0])
        finally:
            env.close()
        results.append(save_case(output, trace, row, digest))
        if len(results) % 10 == 0:
            print(split, checkpoint.name, len(results), flush=True)
    with (output / "episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    impacts = [row["first_contact_speed_m_s"] for row in results if row["first_contact_speed_m_s"] is not None]
    subset = [row for row in results if row["start_outside"]]
    summary = {
        **identity, "episodes": len(results), "settled": sum(row["contact_success"] for row in results),
        "outside_episodes": len(subset), "outside_settled": sum(row["contact_success"] for row in subset),
        "position_gate_reaches": sum(row["position_gate_reached"] for row in results),
        "outcomes": dict(Counter(row["outcome"] for row in results)),
        "median_contact_speed_m_s": float(np.median(impacts)) if impacts else None,
        "first_success_seed": next((row["seed"] for row in results if row["contact_success"]), None),
        "first_failure_seed": next((row["seed"] for row in results if not row["contact_success"]), None),
    }
    write_json(output / "summary.json", summary)
    print(summary, flush=True)
    return summary


def demos(rl, output, protocol):
    output.mkdir(parents=True, exist_ok=True)
    arrays = {k: [] for k in ("state", "color", "target", "action")}
    successes = []
    for seed in range(protocol["demo_seeds_inclusive"][0], protocol["demo_seeds_inclusive"][1] + 1):
        env = make_contact_env(rl, "shaped")
        try:
            trace, result = run_case(env, seed, lambda e, _: reference_action(e))
        finally:
            env.close()
        if result["contact_success"]:
            for name in arrays:
                arrays[name].append(trace[name] if name == "action" else trace[name][:-1])
            successes.append(result)
            if len(successes) >= protocol["demo_max_episodes"]:
                break
    if len(successes) < 64:
        raise RuntimeError(f"Only {len(successes)} reference trials succeeded")
    path = output / "demonstrations.npz"
    with path.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, **{name: np.concatenate(values) for name, values in arrays.items()})
    path.with_suffix(".partial").replace(path)
    write_json(output / "complete.json", {"sha256": sha(path), "successful_episodes": successes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    commands = parser.add_subparsers(dest="mode", required=True)
    training = commands.add_parser("train")
    training.add_argument("output", type=Path)
    training.add_argument("--variant", choices=(ORIGINAL, *VARIANTS), default="shaped")
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--budget", type=int, default=BUDGET)
    training.add_argument("--demo", type=Path)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("output", type=Path)
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--split", choices=("development", "holdout"), required=True)
    commands.add_parser("demos").add_argument("output", type=Path)
    commands.add_parser("preflight").add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    checkpoint = args.checkpoint.resolve() if args.mode == "evaluate" else None
    demo = args.demo.resolve() if args.mode == "train" and args.demo else None
    protocol = json.loads(PROTOCOL.read_text())
    rl, provenance = load_example(args.archive.resolve())
    if args.mode == "train":
        train(rl, provenance, output, args.variant, args.seed, args.budget, demo, protocol)
    elif args.mode == "evaluate":
        evaluate(rl, checkpoint, output, args.split, protocol)
    elif args.mode == "demos":
        demos(rl, output, protocol)
    else:
        preflight(rl, output)


if __name__ == "__main__":
    main()
