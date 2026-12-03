"""Run the matched-budget raw and relative DAgger pilots in the pinned simulator."""
import argparse
from collections import Counter, deque
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from contact_landing import make_contact_env, measure_surfaces
from landing_layouts import create_layout
from paper_landing import ARCHIVE, SCENE, STEPS, TARGET, array_sha, load_example, reset_seed, sha, write_json
from relative_policy import LandingActor, LandingInputs
from vision_target import rotation_from_state
from visual_servo import landing_action


AGENTS = 18
OFFSETS = ((0., 0.), (0., .2), (0., -.2), (.2, 0.), (-.2, 0.),
           (.14, .14), (.14, -.14), (-.14, .14), (-.14, -.14))
MIX = (.65, .35, .15, 0., .2, .1, .05, 0.)
VARIANTS = ("raw", "relative")
WARM_UPDATES = 768
ROUND_UPDATES = 256
EXAMPLES = 128
LOSS_WEIGHTS = (4., 1., 1., .25)
SOURCES = ("relative_imitation.py", "relative_policy.py", "visual_servo.py", "vision_target.py",
           "contact_landing.py", "contact_physics.py", "landing_layouts.py")


def training_layouts(provenance, output):
    source = Path(provenance["source"]) / "datasets/spy_datasets" / SCENE
    layouts = [{}]
    for i, delta in enumerate(OFFSETS[1:], 1):
        layout = create_layout(source, output / "layouts" / f"{i:02d}", np.asarray(TARGET[:2]) + delta)
        layouts.append(layout)
    return layouts


def collect(rl, layout, variants, seed, teacher_share, model=None):
    env = make_contact_env(rl, "shaped", agents=AGENTS, **layout)
    rows = []
    samples = {}
    try:
        obs = reset_seed(env, seed)
        measure_surfaces(env)
        inputs = {variant: LandingInputs(env, variant) for variant in variants}
        goal = np.asarray(env.pad_xy)
        for tick in range(STEPS):
            state = obs["state"]
            rotations = rotation_from_state(state)
            prepared = {variant: encode(obs, rotations) for variant, encode in inputs.items()}
            label = np.stack([
                landing_action(row[2], row[7:10], rotation, goal - row[:2])
                for row, rotation in zip(state, rotations)
            ])
            batch = {"action": label}
            for variant, observation in prepared.items():
                batch.update({f"{variant}_{name}": value for name, value in observation.items()})
            for name, data in batch.items():
                if name not in samples:
                    samples[name] = np.empty((STEPS * AGENTS,) + data.shape[1:], dtype=data.dtype)
                samples[name][tick * AGENTS:(tick + 1) * AGENTS] = data
            action = label if model is None else (1. - teacher_share) * model.predict(prepared[model.variant]) + teacher_share * label
            obs, _, done, infos = env.step(action)
            finished = np.flatnonzero(done)
            for agent in finished:
                row = infos[agent]["landing"]
                rows.append({"block_interactions": (tick + 1) * AGENTS, "teacher_share": teacher_share,
                             "start_seed": seed, "agent": int(agent), "episode_steps": int(infos[agent]["episode"]["l"]),
                             **row})
            for encode in inputs.values():
                encode.reset_done(finished)
        abandoned = np.count_nonzero(env._step_count.numpy())
    finally:
        env.close()
    return samples, rows, int(abandoned)


def corpus(rl, output, layouts, identity):
    metadata = output / "corpus.json"
    filename = output / "corpus.npz"
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        if sha(filename) != saved["sha256"] or identity != saved["protocol"]:
            raise ValueError("Shared demonstrations differ from the registered corpus")
        return saved
    samples, ledger = [], []
    for index, layout in enumerate(layouts):
        batch, episodes, abandoned = collect(rl, layout, VARIANTS, 52000 + index, 1.)
        samples.append(batch)
        ledger.append({"layout": index, "episodes": episodes, "discarded_in_progress": abandoned})
        print(json.dumps({"demonstration_layout": index, "interactions": (index + 1) * AGENTS * STEPS}), flush=True)
    data = {name: np.concatenate([batch[name] for batch in samples]) for name in samples[0]}
    tmp = filename.with_suffix(".partial")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **data)
    tmp.replace(filename)
    saved = {"protocol": identity, "sha256": sha(filename), "demonstration_interactions": len(data["action"]),
             "episode_ledger": ledger}
    write_json(metadata, saved)
    return saved


def reuse_corpus(directory, identity):
    metadata = json.loads((directory / "corpus.json").read_text())
    registered = metadata["protocol"]
    # The new run may use different paths and the actor may mask two inputs.
    # Runtime, layout contents, sampling settings and label-generating code stay matched.
    equivalent = {key: value for key, value in identity.items() if key not in ("layouts", "sources")}
    if any(registered[key] != value for key, value in equivalent.items()):
        raise ValueError("Reference corpus differs in runtime, layout contents or sampling settings")
    actor_sources = {"relative_imitation.py", "relative_policy.py"}
    if any(registered["sources"][name] != digest for name, digest in identity["sources"].items()
           if name not in actor_sources):
        raise ValueError("Reference corpus used different simulator or teacher code")
    if sha(directory / "corpus.npz") != metadata["sha256"]:
        raise ValueError("Reference corpus fingerprint mismatch")
    return metadata


def fit(model, optimizer, reference, learner, rng, updates):
    variant = model.variant
    keys = {"features": f"{variant}_features"}
    if variant == "raw":
        keys["color"] = "raw_color"
    device = next(model.parameters()).device
    weights = torch.tensor(LOSS_WEIGHTS, device=device)
    losses = []
    model.train()
    for _ in range(updates):
        sources = [(reference, rng.integers(len(reference["action"]), size=EXAMPLES if learner is None else EXAMPLES // 2))]
        if learner is not None:
            sources.append((learner, rng.integers(len(learner["action"]), size=EXAMPLES // 2)))
        features = {
            name: torch.as_tensor(np.concatenate([data[key][idx] for data, idx in sources]), device=device)
            for name, key in keys.items()
        }
        labels = torch.as_tensor(np.concatenate([data["action"][idx] for data, idx in sources]), device=device)
        loss = ((model(**features) - labels).square() * weights).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite imitation loss")
    model.eval()
    return float(np.mean(losses))


def save_actor(run, model, round_number):
    checkpoint = run / f"round_{round_number:02d}.pt"
    tmp = checkpoint.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(checkpoint)
    return {"checkpoint": checkpoint.name, "checkpoint_sha256": sha(checkpoint)}


def train_pilot(rl, output, args, identity, layouts, metadata, reference_directory):
    name = "raw-no-xy" if args.mask_absolute_xy else args.variant
    run = output / name / f"seed-{args.seed}"
    run.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = LandingActor(args.variant, mask_absolute_xy=args.mask_absolute_xy).to(device)
    initial_parameters = torch.cat([parameter.detach().flatten() for parameter in model.parameters()]).cpu().numpy()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    fields = ["action", f"{args.variant}_features"]
    if args.variant == "raw":
        fields.append("raw_color")
    with np.load(reference_directory / "corpus.npz") as stored:
        reference = {name: stored[name] for name in fields}
    write_json(run / "manifest.json", {"protocol": identity, "variant": args.variant, "training_seed": args.seed,
                                      "device": args.device, "parameters": sum(p.numel() for p in model.parameters()),
                                      "corpus_sha256": metadata["sha256"], "reference_directory": str(reference_directory),
                                      "mask_absolute_xy": args.mask_absolute_xy, "deterministic": args.deterministic,
                                      "initial_parameters_sha256": array_sha(initial_parameters)})
    started = perf_counter()
    loss = fit(model, optimizer, reference, None, rng, WARM_UPDATES)
    rounds = [{"round": 0, "policy_interactions": 0, "optimizer_updates": WARM_UPDATES,
               "demonstration_interactions": len(reference["action"]), "mean_loss": loss, **save_actor(run, model, 0)}]
    write_json(run / "rounds.json", rounds)
    rolling = deque(maxlen=100)
    policy_only = deque(maxlen=100)
    batches = []
    for number, teacher_share in enumerate(MIX, 1):
        seed = 53000 + args.seed * 100 + number
        layout = layouts[number]
        batch, episodes, abandoned = collect(rl, layout, (args.variant,), seed, teacher_share, model)
        batches.append(batch)
        learner = {name: np.concatenate([sample[name] for sample in batches]) for name in batch}
        loss = fit(model, optimizer, reference, learner, rng, ROUND_UPDATES)
        steps = number * AGENTS * STEPS
        for row in episodes:
            row["policy_interactions"] = steps - AGENTS * STEPS + row["block_interactions"]
            rolling.append(row)
            if teacher_share == 0.:
                policy_only.append(row)
        write_json(run / f"round_{number:02d}_episodes.json", episodes)
        record = {"round": number, "policy_interactions": steps, "optimizer_updates": WARM_UPDATES + number * ROUND_UPDATES,
                  "mean_loss": loss, "teacher_share": teacher_share, "layout": number, "start_seed": seed,
                  "episodes": dict(Counter(row["outcome"] for row in episodes)), "discarded_in_progress": abandoned,
                  "rolling_episodes": len(rolling), "rolling_policy_only_episodes": len(policy_only),
                  "training_success_rate_last_100": float(np.mean([row["outcome"] == "settled" for row in rolling])),
                  "training_teacher_share_last_100": float(np.mean([row["teacher_share"] for row in rolling])),
                  "unassisted_training_success_rate_last_100": float(np.mean([row["outcome"] == "settled" for row in policy_only]))
                  if policy_only else None, "elapsed_s": perf_counter() - started, **save_actor(run, model, number)}
        rounds.append(record)
        write_json(run / "rounds.json", rounds)
        print(json.dumps(record), flush=True)
    write_json(run / "complete.json", rounds[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--variant", choices=("corpus", *VARIANTS), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mask-absolute-xy", action="store_true", help="Keep raw inputs and zero only absolute x and y")
    parser.add_argument("--reference-corpus", type=Path, help="Reuse a matched frozen demonstration directory")
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch operations")
    args = parser.parse_args()
    if not 0 <= args.seed < 10:
        parser.error("use a training seed in [0, 9]")
    if args.mask_absolute_xy and args.variant != "raw":
        parser.error("--mask-absolute-xy requires --variant raw")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rl, provenance = load_example(args.archive.resolve())
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    with (output / ".corpus.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        layouts = training_layouts(provenance, output)
        scenes = [provenance["landing_scene_sha256"]] + [
            sha(Path(layout["scene_path"]) / Path(SCENE).name) for layout in layouts[1:]
        ]
        identity = {"runtime": provenance, "layouts": layouts, "agents": AGENTS, "control_steps_per_block": STEPS,
                    "mixture": list(MIX), "warm_updates": WARM_UPDATES, "round_updates": ROUND_UPDATES,
                    "batch_size": EXAMPLES, "loss_weights": list(LOSS_WEIGHTS), "scene_sha256": scenes,
                    "sources": {name: sha(Path(__file__).with_name(name)) for name in SOURCES}}
        reference_directory = args.reference_corpus.resolve() if args.reference_corpus else output
        metadata = (reuse_corpus(reference_directory, identity) if args.reference_corpus
                    else corpus(rl, output, layouts, identity))
    if args.variant != "corpus":
        train_pilot(rl, output, args, identity, layouts, metadata, reference_directory)


if __name__ == "__main__":
    main()
