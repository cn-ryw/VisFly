"""Render the recorded replay cases with the original observer and onboard RGB."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from paper_landing import ARCHIVE, TARGET, load_example, make_eval_env, sha, write_json


def render_case(rl, cohort, output, case, seed, *, layout=None):
    trace_path = cohort / f"seed_{seed}.npz"
    metadata = json.loads(trace_path.with_suffix(".json").read_text())
    if sha(trace_path) != metadata["file_sha256"]:
        raise ValueError(f"Replay trace hash mismatch for seed {seed}")
    with np.load(trace_path) as trace:
        xyz, state, color, velocity = (trace[key] for key in ("position", "state", "color", "velocity"))
    width, height = 960, 540
    target = (*layout["pad_xy"], TARGET[2]) if layout else TARGET
    points = np.vstack([xyz, target])
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    settings = {
        "mode": "fix", "view": "near", "resolution": [height, width],
        "position": torch.from_numpy(center.astype(np.float32)[None]),
        "trajectory": True, "line_width": 4.0,
    }
    if layout:
        from contact_landing import make_contact_env

        env = make_contact_env(rl, "shaped", render_settings=settings, **layout)
    else:
        env = make_eval_env(rl, settings)
    video = output / f"{case}-seed-{seed}.mp4"
    temp = video.with_suffix(".partial.mp4")
    dt = env.envs.dynamics.ctrl_dt
    fps = round(1 / dt)
    frames = len(state) + fps
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    try:
        env.reset()
        # Avoid showing a stale recovery pose at the beginning of the trajectory.
        env.envs.sceneManager.trajectory[0][0].clear()
        with subprocess.Popen([
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-", "-an",
            "-c:v", "libx264", "-threads", "2", "-crf", "18", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp),
        ], stdin=subprocess.PIPE) as encoder:
            try:
                for index, (position, row, rgb, v) in enumerate(zip(xyz, state, color, velocity)):
                    env.envs.sceneManager.set_pose(
                        torch.from_numpy(position[None].copy()), torch.from_numpy(row[None, 3:7].copy())
                    )
                    rendered = np.asarray(env.render()[0])
                    if rendered.shape[:2] != (height, width) or rendered.dtype != np.uint8:
                        raise ValueError(f"Unexpected observer frame shape or dtype: {rendered.shape}")
                    frame = Image.fromarray(rendered[:, :, :3])
                    onboard = Image.fromarray(rgb.transpose(1, 2, 0)).resize((160, 160), Image.Resampling.NEAREST)
                    frame.paste(onboard, (width - 174, 30))
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((width - 174, 8, width - 14, 30), fill="#191c21")
                    draw.text((width - 166, 8), "Onboard RGB", font=font, fill="white")
                    draw.rectangle((0, height - 37, width, height), fill="#191c21")
                    label = (f"Seed {seed}  |  t {index * dt:.2f} s  |  z {position[2]:.2f} m"
                             f"  |  speed {np.linalg.norm(v):.2f} m/s")
                    final = index == len(state) - 1
                    if final:
                        outcome = metadata.get("outcome") if "contact_success" in metadata else (
                            "LOW-SPEED PASS" if metadata["low_speed_success"] else "LOW-SPEED MISS"
                        )
                        label += "  |  " + outcome.replace("_", " ").upper()
                    draw.text((12, height - 30), label, font=font, fill="white")
                    encoder.stdin.write(frame.tobytes() * (fps + 1 if final else 1))
                    if final:
                        frame.save(video.with_suffix(".png"))
            finally:
                encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"Encoding failed for seed {seed}")
    finally:
        env.close()
    count = int(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
        "-of", "csv=p=0", str(temp),
    ], text=True))
    if count != frames:
        raise ValueError(f"Replay has {count} frames; expected {frames}")
    temp.replace(video)
    return {
        "seed": seed, "case": case, "video": str(video), "video_sha256": sha(video),
        "trace_sha256": metadata["file_sha256"], "frames": count, "fps": fps,
        "checkpoint_sha256": metadata["checkpoint_sha256"], "camera": "historical fixed near",
        "camera_lookat_m": center.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--interrupted", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    split = "smoke" if args.smoke else "holdout"
    cohort = run / "evaluation" / split
    if args.interrupted:
        split = "interrupted"
        record = json.loads((run / "evaluation/interrupted.json").read_text())
        cohort = run / "evaluation" / "development" / f"PPO_{record['checkpoints'][-1]}"
    summary = json.loads((cohort / "summary.json").read_text())
    output = run / "figures" / split
    output.mkdir(parents=True, exist_ok=True)
    rl, _ = load_example(args.archive.resolve())
    cases = []
    for case in ("success", "failure"):
        seed = summary[f"first_low_speed_{case}_seed"]
        if seed is not None:
            cases.append(render_case(rl, cohort, output, case, seed))
    write_json(output / "replays.json", {"cases": cases})


if __name__ == "__main__":
    main()
