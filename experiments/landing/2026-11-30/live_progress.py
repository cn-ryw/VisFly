"""Serve a Chinese, read-only view of the landing experiment on localhost."""
import argparse
from collections import deque
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from paper_landing import ARCHIVE, CHECKPOINTS
from report import digitize


CONTACT_STAGES = {
    "preflight": "核对垫面与接触", "original": "原版训练与评估",
    "pilot_terminal": "只改终止奖励的试训", "pilot_shaped": "增加对准与减速奖励的试训",
    "pilot_demonstration": "示范初始化后的试训", "demonstrations": "收集接地示范",
    "seed1_original": "原版第二种子短程复核", "seed1_improved": "改进组第二种子短程复核",
    "improved": "改进组完整训练", "comparison": "相同起点的接地试飞",
    "report": "整理结果和回放", "complete": "两组实验已归档", "failed": "流程已中断",
}


def read_progress(run, protocol):
    train = run / "train"
    progress_path = train / "progress.json"
    progress = json.loads(progress_path.read_text())
    stop_path = run / "early-stop.json"
    stop = json.loads(stop_path.read_text()) if stop_path.exists() else None
    steps = stop["agent_steps"] if stop else progress["agent_steps"]
    resume_path = train / "resume.json"
    resume_at = json.loads(resume_path.read_text())["start_agent_steps"] if resume_path.exists() else 0
    with (train / "training.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["agent_steps"]) <= steps]
    suffix = [row for row in rows[-41:] if int(row["agent_steps"]) > resume_at]
    effective_path = train / "effective.json"
    goal = json.loads(effective_path.read_text())["target_agent_steps"] if effective_path.exists() else CHECKPOINTS[-1]
    remaining_seconds = None
    if not stop and len(suffix) >= 3:
        rate = (int(suffix[-1]["agent_steps"]) - int(suffix[0]["agent_steps"])) / (
            float(suffix[-1]["elapsed_s"]) - float(suffix[0]["elapsed_s"])
        )
        remaining_seconds = round(max(0, goal - steps) / rate)
    evaluation = run / "evaluation"
    cohort = evaluation / "development" / f"PPO_{steps}" if stop else evaluation / "holdout"
    summary = cohort / "summary.json"
    low_speed_successes = json.loads(summary.read_text())["low_speed_successes"] if summary.exists() else None
    eval_count = sum(1 for _ in evaluation.rglob("seed_*.npz"))
    status = "training"
    if (train / "complete.json").exists():
        status = "evaluation" if not (evaluation / "complete.json").exists() else "report"
    pipeline = run / "pipeline.exit"
    if pipeline.exists():
        status = "complete" if pipeline.read_text().strip() == "0" else "interrupted"
    if stop:
        status = "complete"
    return {
        "status": status,
        "stopped_at_checkpoint": bool(stop),
        "steps": steps,
        "goal": goal,
        "remaining_seconds": remaining_seconds,
        "updated_at": int((stop_path if stop else progress_path).stat().st_mtime),
        "success_rate": float(rows[-1]["native_success_rate"]),
        "resume_at": resume_at,
        "training": [[int(row["agent_steps"]), float(row["native_success_rate"])] for row in rows],
        "evaluation_completed": eval_count,
        "holdout_successes": low_speed_successes,
        "holdout_goal": protocol["low_speed"]["min_holdout_successes"],
    }


def experiment_progress(root, protocol, view):
    phase = json.loads((root / "stage.json").read_text())
    key = phase["stage"].removesuffix("_evaluation")
    status_label = CONTACT_STAGES.get(key, key)
    if phase["stage"].endswith("_evaluation"):
        status_label += " · 试飞"
    if view == "original":
        return {**read_progress(root / "original", protocol), "experiment": True,
                "view": view, "phase": status_label, "compare_with_paper": True}
    if view != "contact":
        raise ValueError("Unknown dashboard view")
    active = phase.get("active_training")
    data = {
        "status": "waiting", "steps": 0, "goal": CHECKPOINTS[-1],
        "updated_at": int((root / "stage.json").stat().st_mtime), "remaining_seconds": None,
        "success_rate": 0., "resume_at": 0, "training": [], "evaluation_completed": 0,
        "holdout_successes": None, "holdout_goal": 80,
    }
    folders = ("improved", key, "seed1_improved", "pilot_demonstration", "pilot_shaped", "pilot_terminal")
    for folder in dict.fromkeys(folders):
        if folder in ("original", "seed1_original"):
            continue
        run = root / folder
        if (run / "train/progress.json").exists():
            data = read_progress(run, protocol)
            if active != f"{folder}/train":
                data["status"] = "waiting"
            break
    holdout = root / "comparison/improved"
    if holdout.exists():
        data["evaluation_completed"] = sum(1 for _ in holdout.glob("seed_*.npz"))
    if key in ("comparison", "report"):
        data["status"] = "evaluation"
    elif key in ("complete", "failed"):
        data["status"] = "complete" if key == "complete" else "interrupted"
    holdout_summary = holdout / "summary.json"
    if holdout_summary.exists():
        data["holdout_successes"] = json.loads(holdout_summary.read_text())["settled"]
    return {**data, "experiment": True, "view": view, "phase": status_label,
            "compare_with_paper": False, "evaluation_goal": 100}


class ResidualProgress:
    def __init__(self, run, training_unit):
        self.run = run
        self.training_unit = training_unit
        self.lock = Lock()
        self.block = 0
        self.rolling = deque(maxlen=100)
        self.points = []
        self.timing = deque(maxlen=20)

    def read(self):
        with self.lock:
            path = self.run / "progress.json"
            progress = json.loads(path.read_text())
            steps, goal = progress["policy_interactions"], progress["target_policy_interactions"]
            for index in range(self.block + 1, progress["block"] + 1):
                record = json.loads((self.run / "journal" / f"{index:04d}" / "record.json").read_text())
                self.rolling.extend(row["outcome"] == "settled" for row in record["episodes"])
                if len(self.rolling) == 100:
                    self.points.append([record["policy_interactions"], sum(self.rolling) / 100.])
                self.timing.append((record["policy_interactions"], record["training_elapsed_s"]))
                self.block = index
            remaining_seconds = None
            if len(self.timing) > 1:
                rate = (self.timing[-1][0] - self.timing[0][0]) / (self.timing[-1][1] - self.timing[0][1])
                remaining_seconds = round(max(0, goal - steps) / rate)
            holdout = self.run / "evaluation" / "holdout" / str(goal)
            nominal = holdout / "nominal"
            status = "training"
            if (holdout / "summary.json").exists():
                status = "complete"
            elif (self.run / "complete.json").exists():
                status = "evaluation"
            elif self.training_unit and subprocess.run(
                    ["systemctl", "--user", "is-active", "--quiet", self.training_unit],
                    timeout=2, check=False).returncode:
                status = "interrupted"
            trials = sorted((self.run / "evaluation" / "development").glob("*/nominal/summary.json"),
                            key=lambda file: int(file.parent.parent.name))
            latest = json.loads(trials[-1].read_text()) if trials else None
            return {
                "status": status, "view": "contact", "residual": True, "compare_with_paper": False,
                "phase": "视觉定位与近地推力修正 · 训练种子 " + str(progress["training_seed"]),
                "steps": steps, "goal": goal, "remaining_seconds": remaining_seconds,
                "updated_at": int(path.stat().st_mtime), "success_rate": progress["strict_training_success_last_100"],
                "training": self.points.copy(), "rolling_episodes": progress["rolling_episodes"],
                "corrected_steps": progress["corrected_steps_total"], "reference_action_steps": progress["reference_action_steps"],
                "evaluation_completed": sum(1 for _ in nominal.glob("*/seed_*.json")),
                "evaluation_goal": 500, "holdout_goal": 488,
                "holdout_successes": (json.loads((nominal / "summary.json").read_text())["successes"]
                                      if (nominal / "summary.json").exists() else None),
                "development": [latest["policy_interactions"], latest["successes"], latest["episodes"]] if latest else None,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--port", type=int, default=6007)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--contact-experiment", action="store_true", help="Show both experiment arms")
    mode.add_argument("--residual-run", action="store_true", help="Show the formal braking experiment")
    parser.add_argument("--training-unit", help="Track whether the formal process is active")
    args = parser.parse_args()
    run = args.run.resolve()
    residual = ResidualProgress(run, args.training_unit) if args.residual_run else None
    reference = []
    if residual is None:
        protocol_path = run / ("original/protocol.json" if args.contact_experiment else "protocol.json")
        protocol = json.loads(protocol_path.read_text())
        reference = digitize(args.archive / "reference/train_curve.png", protocol)[:, :2].tolist()
    page = Path(__file__).with_suffix(".html").read_bytes()

    class ProgressHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            path = url.path
            if path == "/":
                self.write_body(page, "text/html; charset=utf-8")
            elif path == "/progress":
                try:
                    view = parse_qs(url.query).get("view", ["original"])[0]
                    if residual is not None:
                        data = residual.read()
                    else:
                        data = (experiment_progress(run, protocol, view) if args.contact_experiment
                                else read_progress(run, protocol))
                except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
                    self.send_error(503, "Training data temporarily unavailable")
                    return
                self.write_body(json.dumps({**data, "paper": reference}).encode(), "application/json")
            else:
                self.send_error(404)

        def write_body(self, body, media_type):
            self.send_response(200)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", args.port), ProgressHandler) as server:
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
