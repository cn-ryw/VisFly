"""Train the relative landing brake with resumable DAgger and an exact interaction ledger."""
import argparse
from collections import Counter, deque
import fcntl
import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch

from contact_landing import make_contact_env, measure_surfaces
from paper_landing import AGENTS, ARCHIVE, CHECKPOINTS, ROLLOUT, SCENE, STEPS, load_example, reset_seed, sha, write_json
from relative_imitation import training_layouts
from residual_landing import BrakingActor, BrakingGuidance, reference_fraction


PILOT_AGENTS, PILOT_BLOCKS = 18, 8
PILOT_UPDATES, FORMAL_UPDATES, WARM_UPDATES, BATCH = 256, 64, 768, 128
FORMAL_BLOCKS = CHECKPOINTS[-1] // ROLLOUT
FORMAL_CHECKPOINTS = (0, 1_007_616, *CHECKPOINTS[1:])
GUIDANCE_SOURCES = (
    "residual_landing.py", "relative_policy.py", "visual_servo.py", "vision_target.py",
    "contact_landing.py", "contact_physics.py", "landing_layouts.py", "paper_landing.py",
)


def read_json(path):
    return json.loads(path.read_text())


class Samples:
    """Store labeled, active observations without replicating the replay pool on each update."""
    def __init__(self, capacity):
        self.features = np.empty((capacity, 16), dtype=np.float32)
        self.labels = np.empty(capacity, dtype=np.float32)
        self.size = 0

    def extend(self, features, labels):
        end = self.size + len(labels)
        self.features[self.size:end] = features
        self.labels[self.size:end] = labels
        self.size = end

    def save(self, path):
        with path.open("wb") as stream:
            np.savez_compressed(stream, features=self.features[:self.size], labels=self.labels[:self.size])

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            samples = cls(len(data["labels"]))
            samples.extend(data["features"], data["labels"])
        return samples


def collect(rl, layout, agents, seed, model):
    env = make_contact_env(rl, "shaped", agents=agents, **layout)
    episodes, labeled = [], Samples(agents * STEPS)
    gate_reached = np.zeros(agents, dtype=bool)
    corrected_steps, correction_sum = 0, 0.
    try:
        obs = reset_seed(env, seed)
        measure_surfaces(env)
        guidance = BrakingGuidance(env)
        goal = np.asarray(env.pad_xy)
        for tick in range(1, STEPS + 1):
            batch = guidance(obs)
            active = batch.thrust_margin > 1.e-8
            targets = reference_fraction(batch.features[active], batch.rotations[active])
            labeled.extend(batch.features[active], targets)
            fraction = np.zeros(agents, dtype=np.float32)
            if active.any():
                fraction[active] = targets if model is None else model.predict(batch.features[active])
            action = batch.apply(fraction)
            correction = action[:, 0] - batch.controls[:, 0]
            corrected_steps += int(np.count_nonzero(correction > 1.e-6))
            correction_sum += float(correction.sum())
            obs, _, done, infos = env.step(action)
            finished = np.flatnonzero(done)
            end_position = obs["state"][:, :3].copy()
            for agent in finished:
                end_position[agent] = infos[agent]["terminal_observation"]["state"][:3]
            gate_reached |= (end_position[:, 2] <= .15) & (np.abs(end_position[:, :2] - goal) < .25).all(axis=1)
            for agent in finished:
                episode = infos[agent]["episode"]
                episodes.append({
                    "block_interactions": tick * agents, "agent": int(agent), "episode_steps": int(episode["l"]),
                    "contact_return": float(episode["r"]), "position_gate_reached": bool(gate_reached[agent]),
                    **infos[agent]["landing"],
                })
            gate_reached[finished] = False
            guidance.reset_done(finished)
        unfinished = int(np.count_nonzero(env._step_count.numpy()))
    finally:
        env.close()
    return labeled, {
        "episodes": episodes, "counts": dict(Counter(row["outcome"] for row in episodes)),
        "labeled_active_steps": labeled.size, "corrected_steps": corrected_steps,
        "thrust_correction_sum": correction_sum, "unfinished_episodes_at_block_boundary": unfinished,
    }


def initialize_demonstrations(rl, path, layouts, identity, read_only):
    manifest = path / "manifest.json"
    corpus = path / "samples.npz"
    if not manifest.exists():
        if read_only:
            raise FileNotFoundError(manifest)
        path.mkdir(parents=True, exist_ok=True)
        demos = Samples(PILOT_AGENTS * STEPS * len(layouts))
        records = []
        for i, layout in enumerate(layouts):
            batch, record = collect(rl, layout, PILOT_AGENTS, 55_000 + i, None)
            demos.extend(batch.features[:batch.size], batch.labels[:batch.size])
            records.append({"layout_index": i, "reset_seed": 55_000 + i, **record})
            print(f"REFERENCE {(i + 1) * PILOT_AGENTS * STEPS} {record['counts']}", flush=True)
        partial = corpus.with_suffix(".partial")
        demos.save(partial)
        partial.replace(corpus)
        write_json(manifest, {**identity, "sha256": sha(corpus), "actual_reference_interactions": len(layouts) * PILOT_AGENTS * STEPS,
                              "labeled_active_steps": demos.size, "blocks": records})
    recorded = read_json(manifest)
    if any(recorded[key] != value for key, value in identity.items()) or sha(corpus) != recorded["sha256"]:
        raise ValueError("Demonstrations differ from their registered runtime, layouts or source")
    return Samples.load(corpus), recorded


def fit(model, optimizer, demos, replay, rng, updates):
    values = []
    model.train()
    for _ in range(updates):
        if replay is None:
            indices = rng.integers(demos.size, size=BATCH)
            features, labels = demos.features[indices], demos.labels[indices]
        else:
            demo_indices = rng.integers(demos.size, size=BATCH // 2)
            policy_indices = rng.integers(replay.size, size=BATCH // 2)
            features = np.vstack((demos.features[demo_indices], replay.features[policy_indices]))
            labels = np.r_[demos.labels[demo_indices], replay.labels[policy_indices]]
        loss = (model(torch.from_numpy(features)) - torch.from_numpy(labels)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        values.append(loss.item())
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite braking loss")
    model.eval()
    return float(np.mean(values))


def store_block(journal, block, model, optimizer, record, samples=None):
    stage = Path(mkdtemp(prefix=f".{block:04d}-", dir=journal))
    state = stage / "optimizer-and-actor.pt"
    torch.save({"actor": model.state_dict(), "optimizer": optimizer.state_dict()}, state)
    record["state_sha256"] = sha(state)
    if samples is not None:
        samples.save(stage / "labels.npz")
        record["labels_sha256"] = sha(stage / "labels.npz")
    write_json(stage / "record.json", record)
    stage.replace(journal / f"{block:04d}")


def publish_checkpoint(run, journal, record):
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    path = checkpoints / f"steps_{record['policy_interactions']:08d}.pt"
    metadata = path.with_suffix(".json")
    if metadata.exists():
        if sha(path) != read_json(metadata)["checkpoint_sha256"]:
            raise ValueError(f"Published checkpoint differs from its manifest: {path}")
        return
    saved = journal / f"{record['block']:04d}" / "optimizer-and-actor.pt"
    actor = torch.load(saved, weights_only=True, map_location="cpu")["actor"]
    temporary = path.with_suffix(".partial")
    torch.save(actor, temporary)
    temporary.replace(path)
    write_json(metadata, {key: record[key] for key in ("block", "training_seed", "policy_interactions", "optimizer_updates")} |
               {"checkpoint_sha256": sha(path), "training_state_sha256": record["state_sha256"]})


def fixed_checkpoint(record, pilot):
    return pilot or record["policy_interactions"] in FORMAL_CHECKPOINTS


def load_journal(run, journal, identity, replay):
    records = []
    for block, directory in enumerate(sorted(p for p in journal.iterdir() if not p.name.startswith("."))):
        if directory.name != f"{block:04d}":
            raise ValueError(f"Discontinuous rollout ledger: {directory}")
        record = read_json(directory / "record.json")
        if record["block"] != block or record["training_seed"] != identity["training_seed"] or (
                record["policy_interactions"] != block * identity["agents"] * STEPS):
            raise ValueError(f"Invalid rollout counters in {directory}")
        state = directory / "optimizer-and-actor.pt"
        if sha(state) != record["state_sha256"]:
            raise ValueError(f"Invalid rollout state fingerprint: {state}")
        if block:
            labels = directory / "labels.npz"
            if sha(labels) != record["labels_sha256"]:
                raise ValueError(f"Invalid rollout labels fingerprint: {labels}")
            samples = Samples.load(labels)
            if samples.size != record["labeled_active_steps"]:
                raise ValueError(f"Invalid active sample count: {directory}")
            replay.extend(samples.features, samples.labels)
        records.append(record)
        if fixed_checkpoint(record, identity["pilot"]):
            publish_checkpoint(run, journal, record)
    return records


def progress(record, rolling, target, labeled):
    return {
        **{key: record[key] for key in ("block", "training_seed", "policy_interactions", "optimizer_updates",
                                        "training_elapsed_s", "corrected_steps_total")},
        "target_policy_interactions": target, "reference_action_steps": 0, "training_policy_only": True,
        "rolling_episodes": len(rolling),
        "strict_training_success_last_100": sum(r["outcome"] == "settled" for r in rolling) / len(rolling) if rolling else None,
        "training_position_gate_last_100": sum(r["position_gate_reached"] for r in rolling) / len(rolling) if rolling else None,
        "labeled_policy_steps": labeled,
    }


def train(rl, runtime, run, args):
    source = Path(__file__).resolve().parent
    layouts = training_layouts(runtime, run)
    scene_hashes = [runtime["landing_scene_sha256"]] + [
        sha(Path(layout["scene_path"]) / Path(SCENE).name) for layout in layouts[1:]
    ]
    guidance = {"runtime": runtime, "scene_sha256": scene_hashes,
                "guidance_sources": {name: sha(source / name) for name in GUIDANCE_SOURCES}}
    demo_path = args.demonstrations or run / "demonstrations"
    demos, demonstration = initialize_demonstrations(rl, demo_path, layouts, guidance, args.demonstrations is not None)
    agents = PILOT_AGENTS if args.pilot else AGENTS
    blocks = PILOT_BLOCKS if args.pilot else FORMAL_BLOCKS
    updates = PILOT_UPDATES if args.pilot else FORMAL_UPDATES
    target = blocks * agents * STEPS
    identity = {**guidance, "layouts": layouts, "pilot": args.pilot, "training_seed": args.seed,
                "agents": agents, "control_steps_per_block": STEPS, "target_policy_interactions": target,
                "reference_actions_mixed": False, "optimizer": "Adam", "learning_rate": .001,
                "warm_updates": WARM_UPDATES, "block_updates": updates, "batch_size": BATCH, "device": "cpu",
                "demonstrations": str(demo_path), "demonstrations_sha256": demonstration["sha256"],
                "reference_interactions": demonstration["actual_reference_interactions"], "training_source_sha256": sha(Path(__file__))}
    manifest = run / "manifest.json"
    if manifest.exists() and read_json(manifest) != identity:
        raise ValueError("Run is already registered to a different training protocol")
    write_json(manifest, identity)
    journal = run / "journal"
    journal.mkdir(exist_ok=True)
    replay = Samples(target)
    records = load_journal(run, journal, identity, replay)
    if len(records) > blocks + 1:
        raise ValueError("Rollout ledger exceeds this run's budget")
    torch.manual_seed(args.seed)
    model = BrakingActor()
    optimizer = torch.optim.Adam(model.parameters(), lr=identity["learning_rate"])
    rolling = deque(maxlen=100)
    if records:
        state = journal / f"{records[-1]['block']:04d}" / "optimizer-and-actor.pt"
        weights = torch.load(state, weights_only=True, map_location="cpu")
        model.load_state_dict(weights["actor"])
        optimizer.load_state_dict(weights["optimizer"])
        model.eval()
        for record in records:
            rolling.extend(record["episodes"])
        first_block = len(records)
        resumed_seconds = records[-1]["training_elapsed_s"]
        corrected_total = records[-1]["corrected_steps_total"]
        print(f"RESUME {records[-1]['policy_interactions']} {state}", flush=True)
    else:
        start = perf_counter()
        loss = fit(model, optimizer, demos, None, np.random.default_rng(args.seed), WARM_UPDATES)
        record = {"block": 0, "training_seed": args.seed, "episodes": [], "policy_interactions": 0,
                  "optimizer_updates": WARM_UPDATES, "mean_loss": loss, "corrected_steps_total": 0,
                  "training_elapsed_s": perf_counter() - start}
        store_block(journal, 0, model, optimizer, record)
        publish_checkpoint(run, journal, record)
        records.append(record)
        first_block = 1
        resumed_seconds = record["training_elapsed_s"]
        corrected_total = 0
    report = run / "progress.json"
    current = progress(records[-1], rolling, target, replay.size)
    write_json(report, current)
    start = perf_counter()
    while first_block <= min(blocks, args.through_block or blocks):
        number = first_block
        seed_base = 54_000 + args.seed * 100 if args.pilot else 100_000 + args.seed * 10_000
        index = number % len(layouts)
        batch, record = collect(rl, layouts[index], agents, seed_base + number, model)
        replay.extend(batch.features[:batch.size], batch.labels[:batch.size])
        rng = np.random.default_rng(np.random.SeedSequence((args.seed, number, 1)))
        loss = fit(model, optimizer, demos, replay, rng, updates)
        completed_steps = number * agents * STEPS
        corrected_total += record["corrected_steps"]
        for row in record["episodes"]:
            row["agent_steps"] = completed_steps - agents * STEPS + row["block_interactions"]
            row["teacher_share"] = 0.
            row["round"] = number
        rolling.extend(record["episodes"])
        record.update(block=number, training_seed=args.seed, layout_index=index, reset_seed=seed_base + number,
                      policy_interactions=completed_steps, optimizer_updates=WARM_UPDATES + number * updates,
                      mean_loss=loss, training_elapsed_s=resumed_seconds + perf_counter() - start,
                      corrected_steps_total=corrected_total)
        store_block(journal, number, model, optimizer, record, batch)
        if fixed_checkpoint(record, identity["pilot"]):
            publish_checkpoint(run, journal, record)
        current = progress(record, rolling, target, replay.size)
        write_json(report, current)
        print(json.dumps({**current, "outcomes": record["counts"], "block_mean_loss": loss}), flush=True)
        first_block += 1
    if current["policy_interactions"] == target:
        last = run / "checkpoints" / f"steps_{target:08d}.json"
        write_json(run / "complete.json", {**current, **read_json(last), "reference_interactions": demonstration["actual_reference_interactions"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--through-block", type=int, help="Stop after committing the requested block")
    parser.add_argument("--demonstrations", type=Path, help="Reuse the hash-verified demonstration corpus")
    args = parser.parse_args()
    if not 0 <= args.seed < 100 or (args.through_block is not None and args.through_block <= 0):
        parser.error("use a training seed in [0, 99] and a positive block limit")
    run = args.run.resolve()
    if args.demonstrations is not None:
        args.demonstrations = args.demonstrations.resolve()
    run.mkdir(parents=True, exist_ok=True)
    rl, runtime = load_example(args.archive.resolve())
    with (run / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(rl, runtime, run, args)


if __name__ == "__main__":
    main()
