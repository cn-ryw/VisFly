"""Load the 2024 landing example from the verified crossing runtime archive."""
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch


CROSSING_SCRIPTS = Path(__file__).resolve().parents[2] / "crossing" / "2026-11-23"
sys.path.insert(0, str(CROSSING_SCRIPTS))
from paper_runtime import ASSET_REVISION, RENDERER_REVISION, REVISION, array_sha, sha, write_json
sys.path.pop(0)

ARCHIVE = Path(os.environ.get("VISFLY_ARCHIVE", "paper-crossing-20261123")).expanduser().resolve()
SCENE = "configs/garage_landing/garage_landing_0.scene_instance.json"
RENDERER_SHA256 = "2b43e49588093b7e481a6147df7fe487ada75a4065417a08229e8a6558ca1708"
TARGET = (2.0, 0.0, 0.0)
AGENTS, STEPS, EPOCHS = 48, 256, 10
ROLLOUT = AGENTS * STEPS
BUDGET = 10_000_000
CHECKPOINTS = (0, 2_506_752, 5_001_216, 10_002_432)
PROTOCOL = Path(__file__).resolve().with_name("protocol.json")


def load_example(archive):
    archive = archive.resolve()
    source = archive / "source"
    head = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", source, "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if head != REVISION or dirty:
        raise ValueError(f"Expected clean historical VisFly {REVISION}, got {head}: {dirty}")
    os.chdir(source)
    sys.path.insert(0, str(source))
    import habitat_sim._ext.habitat_sim_bindings as bindings
    renderer = Path(bindings.__file__).resolve()
    if (archive / "setup/renderer-lib").resolve() not in renderer.parents:
        raise ValueError(f"Unexpected Habitat-Sim import: {renderer}")
    if sha(renderer) != RENDERER_SHA256:
        raise ValueError(f"Unexpected Habitat-Sim hash: {renderer}")
    assets = (source / "datasets/spy_datasets").resolve()
    if not assets.is_dir():
        raise ValueError(f"Missing historical assets: {assets}")
    catalog = json.loads((archive / "setup/dataset-files.json").read_text())
    for item in catalog:
        path = assets / item["path"]
        if path.stat().st_size != item["size"] or sha(path) != item["sha256"]:
            raise ValueError(f"Asset differs from historical manifest: {path}")
    torch.set_num_threads(1)
    original_argv = sys.argv
    sys.argv = [str(source / "examples/landing/rl.py"), "-t", "1", "-c", "paper_landing"]
    try:
        from examples.landing import rl
    finally:
        sys.argv = original_argv
    scene_path = (source / rl.scene_path).resolve()
    if list(scene_path.glob("*.scene_instance.json")) != [assets / SCENE]:
        raise ValueError(f"Unexpected selection of landing scenes: {scene_path}")
    provenance = {
        "visfly_commit": head,
        "source": str(source),
        "asset_revision": ASSET_REVISION,
        "asset_manifest_sha256": sha(archive / "setup/dataset-files.json"),
        "verified_asset_files": len(catalog),
        "landing_scene": str(assets / SCENE),
        "landing_scene_sha256": sha(assets / SCENE),
        "renderer_commit": RENDERER_REVISION,
        "renderer_path": str(renderer),
        "renderer_sha256": RENDERER_SHA256,
        "python": sys.version,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
    }
    return rl, provenance


def make_eval_env(rl, render_settings=None):
    settings = {"path": rl.scene_path}
    if render_settings is not None:
        settings["render_settings"] = render_settings
    return rl.LandingEnv(
        num_agent_per_scene=1, visual=True, random_kwargs=copy.deepcopy(rl.random_kwargs),
        max_episode_steps=STEPS, scene_kwargs=settings,
    )


def reset_seed(env, seed):
    random.seed(seed)
    np.random.seed(seed)
    env.envs.set_seed(seed)
    torch.manual_seed(seed)
    return env.reset()
