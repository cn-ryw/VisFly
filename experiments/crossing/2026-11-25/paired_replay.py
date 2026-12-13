"""Synchronize the author's top-camera replays and overlay audited three-dimensional distances."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from present_results import ARMS, case_data, choose_case, read_cohort, read_json


def replay(run, arm, cohort, seed):
    xyz, curve, geom = case_data(cohort, seed)
    trajectory = cohort.folder / f"seed_{seed}.npz"
    with np.load(trajectory, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["state"][:, :, :3], xyz[::8])
    success = geom["strict_success"]
    prefix = f"final-{arm}-{seed}"
    # Give the existing renderer one chosen seed without editing the evaluation manifest.
    with TemporaryDirectory(dir=run / "figures") as tmp:
        folder = Path(tmp) / cohort.folder.name
        folder.mkdir()
        (folder / trajectory.name).symlink_to(trajectory)
        info = dict(cohort.summary, best_recording_seed=seed if success else None,
                    failure_recording_seed=None if success else seed)
        (folder / "summary.json").write_text(json.dumps(info))
        renderer = Path(__file__).resolve().parents[1] / "2026-11-23" / "official_replay.py"
        camera = ["--camera-xy", "6.62", "0.63"] if seed == 1031 else []
        subprocess.run([sys.executable, "-B", renderer, run, folder, "--prefix", prefix, *camera], check=True)
    meta, = read_json(run / "figures" / f"{prefix}-replays.json")
    assert meta["seed"] == seed and meta["archived_poses"] == geom["control_steps"] + 1
    pixels = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", meta["video"],
                                     "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    # Original renderer pads each end by 11 extra frames.
    frames = np.frombuffer(pixels, np.uint8).reshape(-1, 540, 960, 3)[11:-11]
    minimum = np.minimum.accumulate(curve)[::8] * 100
    assert len(frames) == len(minimum)
    return frames, minimum, geom


def make_video(run, seed=None):
    final = read_json(run / "setup/protocol.json")["checkpoints"][-1]
    cohorts = [read_cohort(run / "evaluation/development" / a / f"steps_{final}") for a in ARMS]
    seed = choose_case(*cohorts) if seed is None else seed
    assert len({c.records[seed]["first_observation_sha256"] for c in cohorts}) == 1
    out = run / "figures"
    out.mkdir(exist_ok=True)
    clips = [replay(run, a, c, seed) for a, c in zip(ARMS, cohorts)]
    path = out / f"paired-seed{seed}.mp4"
    fonts = Path.home() / ".local/share/fonts/ResearchFonts"
    heading = ImageFont.truetype(str(fonts / "NotoSansCJKsc-Medium.otf"), 34)
    body = ImageFont.truetype(str(fonts / "NotoSansCJKsc-Regular.otf"), 28)
    bold = ImageFont.truetype(str(fonts / "Arialbd.TTF"), 38)
    small = ImageFont.truetype(str(fonts / "Arial.TTF"), 28)
    ink = "#18364c"
    last = max(len(frames) for frames, _, _ in clips) - 1
    process = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
                                "-pix_fmt", "rgb24", "-s", "1920x828", "-r", "25", "-i", "-",
                                "-an", "-c:v", "libx264", "-crf", "17", "-threads", "3",
                                "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    try:
        for step in range(last + 1):
            canvas = Image.new("RGB", (1920, 828), "white")
            draw = ImageDraw.Draw(canvas)
            for j, (frames, minimum, geom) in enumerate(clips):
                x = j * 960
                k = min(step, len(frames) - 1)
                canvas.paste(Image.fromarray(frames[k]), (x, 80))
                label = ("对照组", "机间终止组")[j]
                draw.text((x+34, 40), label, font=heading, fill=ink, anchor="lm")
                draw.text((x+775, 40), "控制步", font=body, fill=ink, anchor="rm")
                draw.text((x+810, 40), str(k), font=bold, fill=ink, anchor="lm")
                draw.text((x+34, 679), "截至此步最近中心距", font=body, fill=ink, anchor="lm")
                color = "#b23819" if minimum[k] < 20 else ink
                draw.text((x+315, 679), f"{minimum[k]:.2f} cm", font=bold, fill=color, anchor="lm")
                state = "飞行中"
                if k == len(frames)-1:
                    state = {"success": "全队安全通过", "collision": "碰撞结束"}.get(geom["strict_outcome"], "未通过")
                    if geom["strict_success"]:
                        color = "#007664"
                    elif geom["first_contact"]:
                        hit = geom["first_contact"]["details"][0]
                        if hit["object"] == "stage_Plane":
                            state = f"{hit['drones'][0]} 号机触地"
                        if hit["object"].startswith("drone_"):
                            state = "机间碰撞  " + " / ".join(map(str, hit["drones"])) + " 号机"
                draw.text((x+924, 679), state, font=heading, fill=color, anchor="rm")
            draw.line((960, 0, 960, 735), fill="#d0dde3", width=3)
            draw.line((30, 733, 1890, 733), fill="#d0dde3", width=2)
            for x, text, font in [(34,"开发集种子",body), (192,str(seed),small), (352,"机间阈值",body),
                                  (482,"20 cm",small), (690,"八倍慢放，结束后停帧",body),
                                  (1180,"两侧视野各自缩放，间距取三维轨迹",body)]:
                draw.text((x, 779), text, font=font, fill=ink, anchor="lm")
            process.stdin.write(canvas.tobytes() * (25 if step == 0 else 60 if step == last else 4))
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Could not encode paired replay")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    make_video(args.run.resolve(), args.seed)
