"""Run the original landing PPO with per-rollout evidence and checkpoints."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import resource
import shutil
import time
import traceback
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback

from paper_landing import (
    AGENTS, ARCHIVE, BUDGET, CHECKPOINTS, EPOCHS, PROTOCOL, ROLLOUT, STEPS,
    array_sha, load_example, sha, write_json,
)


class TrainingRecord(BaseCallback):
    def __init__(self, output, budget, curve, prefix=(), *, seed=0, protocol=PROTOCOL):
        super().__init__()
        self.output = output
        self.budget = budget
        self.seed = seed
        self.protocol = protocol
        self.final = ((budget + ROLLOUT - 1) // ROLLOUT) * ROLLOUT
        self.fixed = {n for n in CHECKPOINTS if n < self.final} | {self.final}
        self.curve = curve
        self.rows = csv.DictWriter(curve, fieldnames=[
            "agent_steps", "rollout", "optimization_epochs", "native_success_rate",
            "native_reward_mean", "train_loss", "finished_episodes", "successful_episodes",
            "elapsed_s", "peak_rss_mib", "torch_peak_reserved_mib",
        ])
        self.rows.writeheader()
        self.rows.writerows(prefix)
        self.curve.flush()
        self.start = time.perf_counter()
        self.episodes = self.wins = self.resets = 0
        self.last_steps = 0
        self.rolling_slot = 0
        self.resume_successes = None
        if prefix:
            last = prefix[-1]
            self.last_steps = int(last["agent_steps"])
            self.episodes = self.resets = int(last["finished_episodes"])
            self.wins = int(last["successful_episodes"])
            self.start -= float(last["elapsed_s"])

    def _on_training_start(self):
        model = self.model
        env = model.env
        dynamics = env.envs.dynamics
        assert (model.n_envs, model.n_steps, model.batch_size, model.n_epochs) == (
            AGENTS, STEPS, ROLLOUT, EPOCHS
        )
        assert model.seed == self.seed and model.device.type == "cuda"
        assert model.lr_schedule(1.0) == 1e-4 and dynamics.ctrl_dt == 0.02 and dynamics.dt == 0.0025
        assert env.max_episode_steps == STEPS and model._total_timesteps == self.budget
        assert model.num_timesteps == self.last_steps
        if self.last_steps:
            self.resume_successes = tuple(model.ep_success_buffer)
        else:
            assert len(model.policy.optimizer.state) == 0
        obs = model._last_obs
        assert set(obs) == {"state", "color", "target"}
        assert obs["color"].shape == (AGENTS, 3, 64, 64) and obs["color"].dtype == np.uint8
        assert all(np.isfinite(np.asarray(obs[key])).all() for key in ("state", "target"))
        write_json(self.output / "effective.json", {
            "seed": model.seed, "agents": model.n_envs, "scenes": env.num_scene,
            "rollout_steps_per_agent": model.n_steps, "batch_size": model.batch_size,
            "epochs_per_rollout": model.n_epochs, "learning_rate": model.lr_schedule(1.0),
            "nominal_agent_steps": self.budget, "target_agent_steps": self.final,
            "start_agent_steps": self.last_steps,
            "max_episode_steps": env.max_episode_steps, "control_dt_s": dynamics.ctrl_dt,
            "physics_dt_s": dynamics.dt, "device": str(model.device),
            "gpu": torch.cuda.get_device_name(), "protocol_sha256": sha(self.protocol),
            "initial_observations": {
                key: {"shape": list(value.shape), "sha256": array_sha(value)}
                for key, value in obs.items()
            },
        })
        if not self.last_steps:
            self.save_checkpoint("PPO_0", 0)

    def _on_step(self):
        obs = self.locals["new_obs"]
        if (not np.isfinite(self.locals["rewards"]).all() or
                not np.isfinite(self.locals["actions"]).all() or
                not all(np.isfinite(np.asarray(obs[k])).all() for k in ("state", "target"))):
            raise FloatingPointError(f"Non-finite rollout data at {self.model.num_timesteps}")
        for index in np.flatnonzero(self.locals["dones"]):
            info = self.locals["infos"][index]
            terminal = info["terminal_observation"]
            if not all(np.isfinite(np.asarray(terminal[k])).all() for k in ("state", "target")):
                raise FloatingPointError(f"Non-finite terminal observation at {self.model.num_timesteps}")
            # The historical environment starts each fresh flight at z = 1.5 ± 0.2 m.
            if not 1.3 - 1e-6 <= obs["state"][index, 2] <= 1.7 + 1e-6:
                raise ValueError(f"Agent {index} did not reset into the configured start range")
            self.resets += 1
            self.episodes += 1
            self.wins += bool(info["is_success"])
        return True

    def _on_rollout_start(self):
        if self.resume_successes is not None:
            # Historical learn() inserts one failure per agent on every call.
            self.model.ep_success_buffer.clear()
            self.model.ep_success_buffer.extend(self.resume_successes)
            self.resume_successes = None
        self.record_update()

    def save_checkpoint(self, name, steps):
        model = self.model
        assert model._n_updates == steps // ROLLOUT * EPOCHS
        final = self.output / f"{name}.zip"
        partial = self.output / f"{name}.partial.zip"
        BaseAlgorithm.save(model, partial)
        with ZipFile(partial) as archive:
            required = {"data", "policy.pth", "policy.optimizer.pth"}
            if archive.testzip() is not None or not required <= set(archive.namelist()):
                raise ValueError(f"Invalid checkpoint {partial}")
        partial.replace(final)
        write_json(final.with_suffix(".json"), {
            "agent_steps": steps, "optimization_epochs": model._n_updates, "sha256": sha(final),
        })
        print(f"CHECKPOINT {name} {steps}", flush=True)

    def record_update(self):
        model = self.model
        steps = model.num_timesteps
        if steps == self.last_steps:
            return
        if steps != self.last_steps + ROLLOUT or model._n_updates != steps // ROLLOUT * EPOCHS:
            raise ValueError(f"Incomplete PPO update at {steps} steps and {model._n_updates} epochs")
        loss = float(model.logger.name_to_value["train/loss"])
        if not math.isfinite(loss) or not all(torch.isfinite(p).all().item() for p in model.policy.parameters()):
            raise FloatingPointError(f"Non-finite loss or policy at {steps}")
        row = {
            "agent_steps": steps, "rollout": steps // ROLLOUT,
            "optimization_epochs": model._n_updates,
            "native_success_rate": float(np.mean(model.ep_success_buffer)),
            "native_reward_mean": float(np.mean([info["r"] for info in model.ep_info_buffer])),
            "train_loss": loss, "finished_episodes": self.episodes, "successful_episodes": self.wins,
            "elapsed_s": round(time.perf_counter() - self.start, 3),
            "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        }
        self.rows.writerow(row)
        self.curve.flush()
        self.last_steps = steps
        if steps in self.fixed:
            self.save_checkpoint(f"PPO_{steps}", steps)
        elif row["rollout"] % 25 == 0:
            self.save_checkpoint(f"rolling_{self.rolling_slot}", steps)
            self.rolling_slot = 1 - self.rolling_slot
        write_json(self.output / "progress.json", row)

    def _on_training_end(self):
        if self.model.num_timesteps != self.final:
            raise RuntimeError(f"Stopped at {self.model.num_timesteps}, expected {self.final}")
        self.record_update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--resume-from", type=Path, help="Cold-resume an interrupted run in a new directory")
    args = parser.parse_args()
    output, source = args.output.resolve(), args.archive.resolve()
    output.mkdir(parents=True)
    budget = 2 * ROLLOUT if args.smoke else BUDGET
    try:
        rl, provenance = load_example(source)
        write_json(output / "provenance.json", provenance)
        rl.save_folder = str(output) + os.sep
        prefix = ()
        if args.resume_from:
            prefix = prepare_resume(args.resume_from.resolve(), output)
            rl.args.weight = "resume-start.zip"
        start = int(prefix[-1]["agent_steps"]) if prefix else 0
        rl.training_params["learning_step"] = budget - start
        original = rl.ppo.learn
        models = []
        with (output / "training.csv").open("x", newline="") as curve:
            recorder = TrainingRecord(output, budget, curve, prefix)

            def learn(model, total_timesteps):
                models.append(model)
                model.policy_save_path = str(output / "official_final")
                if prefix:
                    verify_resume_model(model, prefix[-1])
                    assert model._last_obs is None
                    model.tensorboard_log = str(output)
                return original(model, total_timesteps, callback=recorder, reset_num_timesteps=not prefix)

            try:
                with patch.object(rl.ppo, "learn", learn):
                    rl.main()
            finally:
                for model in models:
                    model.env.close()
        if args.smoke and not recorder.resets:
            raise RuntimeError("Smoke run did not observe an automatic reset")
        final = output / f"PPO_{recorder.final}.zip"
        loaded = rl.ppo.load(final, device="cpu")
        if (loaded.num_timesteps != recorder.final or loaded._n_updates != recorder.final // ROLLOUT * EPOCHS
                or not loaded.policy.optimizer.state):
            raise ValueError(f"Reloaded checkpoint did not have the expected training state: {final}")
        write_json(output / "complete.json", {
            "agent_steps": recorder.final, "optimization_epochs": loaded._n_updates,
            "verified_automatic_resets": recorder.resets, "elapsed_s": time.perf_counter() - recorder.start,
            "checkpoint": final.name, "checkpoint_sha256": sha(final),
        })
    except BaseException:
        write_json(output / "failure.json", {"traceback": traceback.format_exc()})
        raise


def verify_resume_model(model, row):
    start = int(row["agent_steps"])
    epochs = int(row["optimization_epochs"])
    adam = model.policy.optimizer
    if (model.num_timesteps != start or model._n_updates != epochs or not isinstance(adam, torch.optim.Adam)
            or len(adam.state) != sum(len(group["params"]) for group in adam.param_groups)
            or {int(value["step"].item()) for value in adam.state.values()} != {epochs}):
        raise ValueError("Reloaded PPO counters or Adam state differ from the checkpoint")
    np.testing.assert_allclose(float(np.mean(model.ep_success_buffer)), float(row["native_success_rate"]))
    np.testing.assert_allclose(float(np.mean([info["r"] for info in model.ep_info_buffer])),
                               float(row["native_reward_mean"]))


def prepare_resume(source, output):
    from report import load_training

    train = source / "train"
    if (not (train / "failure.json").is_file() or (train / "complete.json").exists()
            or (train / "resume.json").exists() or sha(source / "protocol.json") != sha(PROTOCOL)):
        raise ValueError("Expected an interrupted original run using the frozen protocol")
    progress, rows, _, _, _ = load_training(source, interrupted=True)
    interruption = json.loads((source / "interrupted-summary.json").read_text())
    record = interruption["checkpoint"]
    start = record["agent_steps"]
    snapshot = train / record["file"]
    if not 0 < start <= progress["agent_steps"] < CHECKPOINTS[-1] or sha(snapshot) != record["sha256"]:
        raise ValueError(f"Invalid recovery snapshot: {snapshot}")
    prefix = [row for row in rows if int(row["agent_steps"]) <= start]
    if not prefix or int(prefix[-1]["agent_steps"]) != start:
        raise ValueError("Recovery snapshot must align with a complete rollout")
    saved = output / "resume-start.zip"
    shutil.copyfile(snapshot, saved)
    if sha(saved) != record["sha256"]:
        raise ValueError("Recovered checkpoint copy failed verification")
    for steps in (n for n in CHECKPOINTS if n <= start):
        for extension in (".zip", ".json"):
            filename = f"PPO_{steps}{extension}"
            shutil.copyfile(train / filename, output / filename)
    event_dir, = train.glob("PPO_paper_landing_*")
    shutil.copytree(event_dir, output / "prefix-events")
    write_json(output / "resume.json", {
        "mode": "cold_resume", "source_run": str(source), "source_checkpoint": str(snapshot),
        "checkpoint_sha256": record["sha256"], "start_agent_steps": start,
        "source_agent_steps": progress["agent_steps"], "discarded_steps": progress["agent_steps"] - start,
        "continuation_seed": 0, "fresh_episodes": True,
    })
    return prefix


if __name__ == "__main__":
    main()
