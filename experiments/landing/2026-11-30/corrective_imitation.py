"""Train and evaluate the landing imitation protocol in the pinned runtime."""
import argparse
from collections import Counter, deque
import csv
import fcntl
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from stable_baselines3.common.base_class import BaseAlgorithm

from contact_experiment import PROTOCOL as CONTACT_PROTOCOL, initialize_from_demo, run_case, save_case
from contact_landing import make_contact_env, reference_action
from paper_landing import ARCHIVE, TARGET, load_example, reset_seed, sha, write_json


PROTOCOL = Path(__file__).with_name("imitation_protocol.json")
FIELDS = ("state", "color", "target", "action")
VARIANTS = ("expert", "uniform", "near-pad")


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verified_checkpoint(rl, path):
    digest = sha(path)
    if read(path.with_suffix(".json"))["sha256"] != digest:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    return rl.ppo.load(path, device="cpu"), digest


def save_checkpoint(model, folder, name, steps):
    path = folder / f"{name}.zip"
    temporary = folder / f"{name}.partial.zip"
    BaseAlgorithm.save(model, temporary)
    temporary.replace(path)
    write_json(path.with_suffix(".json"), {
        "agent_steps": model.num_timesteps, "training_collection_steps": steps, "sha256": sha(path),
    })
    return path


def demonstration_data(folder, replayed_attempts):
    metadata = read(folder / "complete.json")
    path = folder / "demonstrations.npz"
    if sha(path) != metadata["sha256"]:
        raise ValueError("Initial demonstrations differ from the recorded corpus")
    with np.load(path) as data:
        reference = {key: data[key] for key in FIELDS}
    attempts = sorted(metadata["successful_episodes"] + replayed_attempts, key=lambda row: row["seed"])
    if sum(row["steps"] for row in attempts if row["contact_success"]) != len(reference["action"]):
        raise ValueError("Initial demonstration interaction ledger is inconsistent")
    steps = 0
    outcomes = []
    for row in attempts:
        steps += row["steps"]
        outcomes.append(episode(steps, 0, 1., row["seed"], 0, row))
    return reference, outcomes


def episode(steps, iteration, teacher_share, seed, agent, row):
    return {"training_collection_steps": steps, "round": iteration, "teacher_share": teacher_share,
            "seed": seed, "agent": agent, "outcome": row["outcome"], "settled": row["outcome"] == "settled"}


def expert_actions(env):
    flight = env.envs.dynamics
    position, velocity, rotation = env.position, env.velocity, flight._orientation.R
    commands = []
    for index in range(env.num_envs):
        attitude = SimpleNamespace(R=rotation[:, :, index:index + 1])
        drone = SimpleNamespace(_orientation=attitude, support=flight.support[index:index + 1])
        view = SimpleNamespace(position=position[index:index + 1], velocity=velocity[index:index + 1],
                               envs=SimpleNamespace(dynamics=drone), pad_xy=env.pad_xy)
        commands.append(reference_action(view)[0])
    return np.stack(commands)


def collect(env, model, seed, teacher_share, control_steps, start_steps, iteration):
    obs = reset_seed(env, seed)
    samples = {name: [] for name in FIELDS}
    outcomes = []
    for tick in range(1, control_steps + 1):
        label = expert_actions(env)
        prediction = model.predict(obs, deterministic=True)[0]
        for name in FIELDS[:-1]:
            samples[name].append(np.asarray(obs[name]).copy())
        samples["action"].append(label)
        obs, _, done, infos = env.step(teacher_share * label + (1 - teacher_share) * prediction)
        for agent in np.flatnonzero(done):
            outcomes.append(episode(start_steps + tick * env.num_envs, iteration, teacher_share, seed,
                                    int(agent), infos[agent]["landing"]))
    batch = {name: np.concatenate(values) for name, values in samples.items()}
    state = batch["state"]
    batch["near_pad"] = (state[:, 2] < .4) & (np.max(np.abs(state[:, :2] - env.pad_xy), axis=1) < .23)
    return batch, outcomes


def fit(model, reference, batch, rng, settings, focus):
    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=settings["learning_rate"])
    weights = torch.tensor(settings["weights"])
    policy.set_training_mode(True)
    state = batch["state"]
    near = np.flatnonzero(batch["near_pad"])
    if focus and len(near) < 64:
        raise ValueError(f"Only {len(near)} near-pad examples in the declared sampling pool")
    losses = []
    for _ in range(settings["epochs"]):
        values = []
        for _ in range(settings["updates_per_epoch"]):
            sources = [(reference, rng.integers(len(reference["action"]), size=settings["reference_examples"])),
                       (batch, rng.integers(len(state), size=settings["general_examples"]))]
            if settings["focus_examples"]:
                population = near if focus else len(state)
                sources.append((batch, rng.choice(population, size=settings["focus_examples"])))
            data = {name: np.concatenate([source[name][idx] for source, idx in sources]) for name in FIELDS}
            obs, _ = policy.obs_to_tensor({name: data[name] for name in FIELDS[:-1]})
            prediction = policy.get_distribution(obs).distribution.mean
            loss = ((prediction - torch.as_tensor(data["action"])).square() * weights).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            values.append(loss.item())
        losses.append(float(np.mean(values)))
    if not np.isfinite(losses).all():
        raise FloatingPointError("Non-finite imitation loss")
    return losses, len(near)


def train(rl, provenance, args):
    start = perf_counter()
    protocol = read(PROTOCOL)
    output = args.output
    output.mkdir(parents=True)
    source = args.history
    demo_dir = source / "demonstrations"
    history = source / "diagnostics/closed-loop-imitation"
    reference_budget = read(history / "reference-budget.json")
    reference, training_outcomes = demonstration_data(demo_dir, reference_budget["failed_attempts_replayed"])
    steps = training_outcomes[-1]["training_collection_steps"]
    template = args.initial_checkpoint
    if template is None:
        template = (source / "pilot_demonstration/train/PPO_0.zip" if args.archived_initialization
                    else source / "original/train/PPO_0.zip")
    model, template_hash = verified_checkpoint(rl, template)
    optimizer_updates = 0
    if not args.archived_initialization and args.initial_checkpoint is None:
        model.seed = args.seed
        model._setup_model()
        demo_settings = read(CONTACT_PROTOCOL)
        initialize_from_demo(model, demo_dir / "demonstrations.npz", demo_settings, args.seed, output)
        usable_frames = int(.9 * len(reference["action"]))
        optimizer_updates = demo_settings["demo_epochs"] * int(np.ceil(usable_frames / demo_settings["demo_batch_size"]))
    layouts = [read(path) if path.name != "nominal" else {} for path in args.train_layout] or [{}]
    write_json(output / "manifest.json", {
        **provenance, "seed": args.seed, "variant": args.variant, "protocol": protocol,
        "protocol_sha256": sha(PROTOCOL), "contact_protocol_sha256": sha(CONTACT_PROTOCOL),
        "template_checkpoint_sha256": template_hash, "archived_initialization": args.archived_initialization,
        "demonstrations_sha256": read(demo_dir / "complete.json")["sha256"],
        "reference_budget_sha256": sha(history / "reference-budget.json"),
        "reference_collection_steps": steps, "reference_retained_samples": len(reference["action"]),
        "initial_checkpoint": str(template), "layouts": layouts,
        "training_collection_scope": "shared expert corpus and new collection in this run",
    })
    checkpoint = save_checkpoint(model, output, "round_00", steps)
    rounds = [{"round": 0, "checkpoint": checkpoint.name, "training_collection_steps": steps,
               "optimizer_updates": optimizer_updates}]
    rolling = deque((row["settled"] for row in training_outcomes), maxlen=100)
    for phase_number, settings in enumerate(protocol["phases"]):
        batches = []
        rng = np.random.default_rng(settings["seed_base"] + args.seed * 100)
        env, current_layout = None, None
        try:
            for index, ratio in enumerate(settings["teacher_shares"], 1):
                iteration = len(rounds)
                if iteration > args.rounds:
                    break
                layout = layouts[(iteration - 1) % len(layouts)]
                if env is None or current_layout != layout:
                    if env is not None:
                        env.close()
                    env = make_contact_env(rl, "shaped", agents=protocol["agents"], **layout)
                    current_layout = layout
                share = 1. if args.variant == "expert" else ratio
                seed = settings["seed_base"] + args.seed * 100 + index
                batch, outcomes = collect(env, model, seed, share, protocol["control_steps_per_round"], steps, iteration)
                batches.append(batch)
                selected = batches[-2:] if phase_number else batches
                pool = {key: np.concatenate([row[key] for row in selected]) for key in batch}
                losses, near = fit(model, reference, pool, rng, settings, phase_number and args.variant == "near-pad")
                steps += len(batch["action"])
                optimizer_updates += len(losses) * settings["updates_per_epoch"]
                rolling.extend(row["settled"] for row in outcomes)
                training_outcomes.extend(outcomes)
                checkpoint = save_checkpoint(model, output, f"round_{iteration:02d}", steps)
                row = {"round": iteration, "seed": seed, "teacher_share": share, "checkpoint": checkpoint.name,
                       "training_collection_steps": steps, "optimizer_updates": optimizer_updates,
                       "pad_xy": list(env.pad_xy),
                       "epoch_losses": losses, "near_pad_pool": near, "counts": dict(Counter(x["outcome"] for x in outcomes)),
                       "training_success_rate_last_100": float(np.mean(rolling)), "elapsed_s": perf_counter() - start}
                rounds.append(row)
                write_json(output / "rounds.json", rounds)
                write_csv(output / "training-episodes.csv", training_outcomes)
                print(json.dumps(row), flush=True)
        finally:
            if env is not None:
                env.close()
    write_json(output / "complete.json", {"rounds": len(rounds) - 1, "checkpoint": checkpoint.name,
                                          "checkpoint_sha256": sha(checkpoint), "training_collection_steps": steps})


def score(rl, checkpoint, output, seeds, scene_path=None, pad_xy=TARGET[:2]):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return score_episodes(rl, checkpoint, output, seeds, scene_path, pad_xy)


def score_episodes(rl, checkpoint, output, seeds, scene_path, pad_xy):
    model, digest = verified_checkpoint(rl, checkpoint)
    identity = {"checkpoint": str(checkpoint), "checkpoint_sha256": digest, "seeds_inclusive": list(seeds),
                "protocol_sha256": sha(PROTOCOL), "contact_protocol_sha256": sha(CONTACT_PROTOCOL)}
    if scene_path is not None:
        identity.update(scene_path=scene_path, pad_xy=list(pad_xy))
    manifest = output / "manifest.json"
    if manifest.exists() and read(manifest) != identity:
        raise ValueError(f"Output is bound to a different evaluation: {output}")
    write_json(manifest, identity)
    previous = read(output / "summary.json") if (output / "summary.json").exists() else None
    started = perf_counter()
    new_episodes = 0
    env = make_contact_env(rl, "shaped", scene_path=scene_path, pad_xy=pad_xy)
    rows = []
    outcomes_with_examples = set()
    try:
        for seed in range(seeds[0], seeds[1] + 1):
            record = output / f"seed_{seed}.json"
            if record.exists():
                row = read(record)
                if row["checkpoint_sha256"] != digest:
                    raise ValueError(f"Episode does not match checkpoint: {record}")
                if "file_sha256" in row:
                    if sha(record.with_suffix(".npz")) != row["file_sha256"]:
                        raise ValueError(f"Episode trace hash mismatch: {record}")
                    outcomes_with_examples.add(row["outcome"])
            else:
                new_episodes += 1
                trace, row = run_case(env, seed, lambda _, obs: model.predict(obs, deterministic=True)[0])
                if row["outcome"] not in outcomes_with_examples:
                    row = save_case(output, trace, row, digest)
                    outcomes_with_examples.add(row["outcome"])
                else:
                    row["checkpoint_sha256"] = digest
                    write_json(record, row)
            rows.append(row)
    finally:
        env.close()
    write_csv(output / "episodes.csv", rows)
    outside = [row for row in rows if row["start_outside"]]
    speeds = [row["first_contact_speed_m_s"] for row in rows if row["first_contact_speed_m_s"] is not None]
    summary = {**identity, "episodes": len(rows), "settled": sum(row["contact_success"] for row in rows),
               "outside_episodes": len(outside), "outside_settled": sum(row["contact_success"] for row in outside),
               "outcomes": dict(Counter(row["outcome"] for row in rows)),
               "median_contact_speed_m_s": float(np.median(speeds)) if speeds else None,
               "p90_contact_speed_m_s": float(np.percentile(speeds, 90)) if speeds else None,
               "elapsed_s": previous["elapsed_s"] if previous and not new_episodes else perf_counter() - started}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def score_run(rl, run, output, final_only):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run-evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        score_rounds_and_holdout(rl, run, output, final_only)


def score_rounds_and_holdout(rl, run, output, final_only):
    protocol = read(PROTOCOL)
    completion = read(run / "complete.json")
    rounds = read(run / "rounds.json")
    final = rounds[-1]
    if completion["checkpoint_sha256"] != sha(run / final["checkpoint"]):
        raise ValueError(f"Final checkpoint no longer matches the completed run: {run}")
    points, initial = [], None
    for row in rounds[-1:] if final_only else rounds:
        folder = output / "development" / f"round_{row['round']:02d}"
        result = score(rl, run / row["checkpoint"], folder, protocol["development_seeds_inclusive"])
        lo, hi = protocol["development_seeds_inclusive"]
        observations = [read(folder / f"seed_{seed}.json")["initial_obs_sha256"] for seed in range(lo, hi + 1)]
        if initial and observations != initial:
            raise ValueError("Development starts differ among checkpoints")
        initial = observations
        points.append({**{name: row[name] for name in ("round", "checkpoint", "training_collection_steps")},
                       "settled": result["settled"], "episodes": result["episodes"],
                       "outside_settled": result["outside_settled"], "outside_episodes": result["outside_episodes"],
                       "training_success_rate_last_100": row.get("training_success_rate_last_100", "")})
        write_csv(output / "development-curve.csv", points)
    result = score(rl, run / final["checkpoint"], output / "holdout", protocol["holdout_seeds_inclusive"])
    write_json(output / "complete.json", {
        "evaluated_checkpoints": len(points), "final": result,
        "passed": result["settled"] >= protocol["holdout_min_settled"]
        and bool(result["outside_episodes"])
        and result["outside_settled"] / result["outside_episodes"] >= protocol["holdout_min_outside_rate"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    commands = parser.add_subparsers(dest="mode", required=True)
    training = commands.add_parser("train")
    training.add_argument("output", type=Path)
    training.add_argument("--history", type=Path, required=True)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--variant", choices=VARIANTS, default="near-pad")
    initialization = training.add_mutually_exclusive_group()
    initialization.add_argument("--archived-initialization", action="store_true")
    initialization.add_argument("--initial-checkpoint", type=Path)
    training.add_argument("--train-layout", type=Path, action="append", default=[],
                          help="Ordered layout manifest; use 'nominal' for the original garage")
    training.add_argument("--rounds", type=int, choices=range(1, 9), default=8)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("output", type=Path)
    evaluation.add_argument("--layout", type=Path)
    cohorts = evaluation.add_mutually_exclusive_group(required=True)
    cohorts.add_argument("--split", choices=("development", "holdout", "historical"))
    cohorts.add_argument("--seeds", type=int, nargs=2)
    run_evaluation = commands.add_parser("evaluate-run")
    run_evaluation.add_argument("run", type=Path)
    run_evaluation.add_argument("output", type=Path)
    run_evaluation.add_argument("--final-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.mode == "train":
        args.history = args.history.resolve()
        args.initial_checkpoint = args.initial_checkpoint.resolve() if args.initial_checkpoint else None
        args.train_layout = [path.resolve() for path in args.train_layout]
        if args.seed < 0 or (args.archived_initialization and args.seed != 0):
            parser.error("use a nonnegative seed; archived initialization is only for seed 0")
    elif args.mode == "evaluate":
        args.checkpoint = args.checkpoint.resolve()
        args.seeds = args.seeds or read(PROTOCOL)[f"{args.split}_seeds_inclusive"]
        if not 0 <= args.seeds[0] <= args.seeds[1]:
            parser.error("give an increasing nonnegative seed range")
    else:
        args.run = args.run.resolve()
    rl, provenance = load_example(args.archive.resolve())
    if args.mode == "train":
        train(rl, provenance, args)
    elif args.mode == "evaluate":
        layout = read(args.layout) if args.layout else {}
        score(rl, args.checkpoint, args.output, args.seeds, **layout)
    else:
        score_run(rl, args.run, args.output, args.final_only)


if __name__ == "__main__":
    main()
