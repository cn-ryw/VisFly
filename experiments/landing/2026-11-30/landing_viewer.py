"""Run representative held-out landing episodes in a live desktop simulator."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk
import torch

from contact_landing import make_contact_env, measure_surfaces
from paper_landing import TARGET, load_example, reset_seed, sha
from residual_score import BrakingActor, Trial


FORMAL_RUN = Path("residual-formal/seed-0")
FINAL_STEPS = 10_002_432
WIDTH, HEIGHT = 960, 540
SPEED = 0.6
TITLE = "VisFly 降落仿真 · 场景与起点"
OUTCOMES = {
    "settled": "成功停稳",
    "timeout": "超时，未完成降落",
    "obstacle": "碰到障碍",
    "outside_pad": "垫外触地",
    "hard_impact": "触地过快",
    "body_strike": "机身触地",
    "out_of_bounds": "飞出边界",
}
PRESETS = (
    ("nominal", "原始车库", (57000, 57335, 57394)),
    ("left-35cm", "车库 · 垫左移 35 厘米", (58003, 58069, 58089)),
    ("right-35cm", "车库 · 垫右移 35 厘米", (58003, 58069, 58089)),
    ("apartment", "公寓", (59001, 59142, 59000, 59027)),
)


@dataclass(frozen=True)
class Case:
    scene: str
    seed: int
    start: tuple
    pad_xy: tuple
    expected: str

    @property
    def label(self):
        offset = np.linalg.norm(np.subtract(self.start[:2], self.pad_xy))
        return f"种子 {self.seed}   ·   离垫中心 {offset:.2f} 米"


def load_cases(study):
    holdout = study / FORMAL_RUN / f"evaluation/holdout/{FINAL_STEPS}"
    cases = []
    layouts = {"nominal": {}}
    for key, _, seeds in PRESETS:
        if key != "nominal":
            path = study / "formal-protocol/layouts" / key / "layout.json"
            layouts[key] = json.loads(path.read_text())
        pad = layouts[key].get("pad_xy", TARGET[:2])
        for seed in seeds:
            records = sorted((holdout / key).glob(f"*/seed_{seed}.json"))
            if len(records) != 1:
                raise ValueError(f"Expected one record for {key}, seed {seed}, in {holdout}")
            record, = records
            row = json.loads(record.read_text())
            cases.append(Case(key, seed, tuple(row[f"start_{axis}_m"] for axis in "xyz"),
                              tuple(pad), row["outcome"]))
    return cases, layouts


class Simulation:
    def __init__(self, layouts, archive, study):
        self.layouts = layouts
        self.env = self.scene = None
        checkpoint = study / FORMAL_RUN / f"checkpoints/steps_{FINAL_STEPS}.pt"
        metadata = json.loads(checkpoint.with_suffix(".json").read_text())
        if sha(checkpoint) != metadata["checkpoint_sha256"]:
            raise ValueError("Checkpoint fingerprint mismatch")
        self.rl, _ = load_example(archive)
        self.actor = BrakingActor()
        self.actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.actor.eval()

    def start(self, case):
        look_at = [(case.start[0] + case.pad_xy[0]) / 2,
                   (case.start[1] + case.pad_xy[1]) / 2, case.start[2] / 2]
        view, position = "near", torch.tensor([look_at], dtype=torch.float32)
        if case.scene == "apartment":
            view = "custom"
            position = torch.tensor([[2.8, -.5, 1.75], [2., 0., .86]], dtype=torch.float32)
        if self.scene != case.scene:
            self.close()
            camera = {"mode": "fix", "view": view, "resolution": [HEIGHT, WIDTH],
                      "position": position, "trajectory": True, "line_width": 4.0}
            self.env = make_contact_env(self.rl, "shaped", render_settings=camera,
                                        **self.layouts[case.scene])
            self.obs = reset_seed(self.env, case.seed)
            measure_surfaces(self.env)
            self.scene = case.scene
        else:
            self.obs = reset_seed(self.env, case.seed)
            self.env.envs.sceneManager.render_settings.update(view=view, position=position)
        self.env.envs.sceneManager.trajectory[0][0].clear()
        self.policy = Trial(self.env, self.actor)
        self.case, self.steps, self.contact = case, 0, None
        self.route = [self.position[:2].copy()]
        if not np.allclose(self.position, case.start, atol=1e-6, rtol=0.):
            raise ValueError(f"Starting position differs from held-out record for seed {case.seed}")

    @property
    def position(self):
        return np.asarray(self.obs["state"][0][:3])

    @property
    def dt(self):
        return self.env.envs.dynamics.ctrl_dt

    def advance(self):
        action, _ = self.policy.predict(self.obs, deterministic=True)
        self.obs, _, done, infos = self.env.step(action, is_test=True)
        self.route.append(self.position[:2].copy())
        self.steps += 1
        if done[0]:
            self.contact = infos[0]["landing"]

    def frame(self):
        rgb = np.asarray(self.env.render()[0])[:, :, :3]
        onboard = np.asarray(self.obs["color"][0]).transpose(1, 2, 0)
        return Image.fromarray(rgb), Image.fromarray(onboard)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = self.scene = None


def check(cases, layouts, archive, study):
    sim = Simulation(layouts, archive, study)
    try:
        for case in cases:
            sim.start(case)
            sim.frame()
            while sim.contact is None:
                sim.advance()
            sim.frame()
            result = sim.contact["outcome"]
            print(f"{case.scene} seed {case.seed} steps {sim.steps} {result}", flush=True)
            if result != case.expected:
                raise ValueError(f"Expected {case.expected}, got {result}")
    finally:
        sim.close()


class Viewer:
    def __init__(self, root, cases, layouts, archive, study):
        self.root, self.cases, self.layouts = root, cases, layouts
        self.archive, self.study = archive, study
        self.sim = None
        self.index = 0
        self.paused = False
        self.deadline = 0.
        self.scene_names = [name for _, name, _ in PRESETS]
        self.scene_keys = [key for key, _, _ in PRESETS]
        self.autoplay = tk.BooleanVar(root, value=True)
        self.status = tk.StringVar(root, value="正在加载场景和最终权重…")
        self.details = tk.StringVar(root)
        root.title(TITLE)
        root.resizable(False, False)
        root.attributes("-topmost", True)
        root.after(1800, lambda: root.attributes("-topmost", False))

        controls = ttk.Frame(root, padding=(12, 10))
        controls.pack(fill="x")
        ttk.Label(controls, text="场景").pack(side="left", padx=(0, 6))
        self.scene_choice = ttk.Combobox(controls, values=self.scene_names, width=23, state="readonly")
        self.scene_choice.pack(side="left", padx=(0, 14))
        self.scene_choice.bind("<<ComboboxSelected>>", self.select_scene)
        ttk.Label(controls, text="起点").pack(side="left", padx=(0, 6))
        self.start_choice = ttk.Combobox(controls, width=29, state="readonly")
        self.start_choice.pack(side="left", padx=(0, 14))
        self.start_choice.bind("<<ComboboxSelected>>", self.select_start)
        ttk.Button(controls, text="上一组", command=lambda: self.choose(self.index - 1)).pack(side="left")
        ttk.Button(controls, text="下一组", command=lambda: self.choose(self.index + 1)).pack(side="left")
        self.pause_button = ttk.Button(controls, text="暂停", command=self.toggle)
        self.pause_button.pack(side="left", padx=3)
        ttk.Button(controls, text="重来", command=lambda: self.choose(self.index)).pack(side="left")
        ttk.Checkbutton(controls, text="自动轮播", variable=self.autoplay).pack(side="left", padx=8)

        body = tk.Frame(root, bg="#191c21")
        body.pack(fill="x")
        self.observer = tk.Label(body, bg="#191c21", width=WIDTH, height=HEIGHT, borderwidth=0)
        self.blank = ImageTk.PhotoImage(Image.new("RGB", (WIDTH, HEIGHT), "#191c21"))
        self.observer.configure(image=self.blank)
        self.observer.pack(side="left")
        side = tk.Frame(body, bg="#191c21", padx=12, pady=12)
        side.pack(side="left", fill="y")
        for title in ("机载摄像头", "俯视轨迹"):
            tk.Label(side, text=title, bg="#191c21", fg="#f2f4f6",
                     font=("Noto Sans CJK SC", 12), anchor="w").pack(fill="x", pady=(6, 4))
            if title == "机载摄像头":
                self.camera = tk.Label(side, bg="#10151b", borderwidth=0)
                self.camera.pack()
            else:
                self.map = tk.Canvas(side, width=172, height=172, highlightthickness=0, bg="#10151b")
                self.map.pack()
        tk.Label(side, text="○ 起点   ● 无人机\n□ 降落垫", justify="left",
                 bg="#191c21", fg="#c4cbd6", font=("Noto Sans CJK SC", 10),
                 anchor="w").pack(fill="x", pady=5)

        for var, size in ((self.status, 13), (self.details, 11)):
            tk.Label(root, textvariable=var, bg="#191c21", fg="#f2f4f6",
                     font=("Noto Sans CJK SC", size), anchor="w", padx=13, pady=4).pack(fill="x")
        ttk.Label(root, text="0.6 倍速  ·  空格 暂停或继续  ·  ← → 上一组或下一组  ·  R 重来  ·  Esc 关闭",
                  padding=(12, 8)).pack(fill="x")
        root.bind("<space>", self.toggle_key)
        root.bind("<Left>", self.previous_key)
        root.bind("<Right>", self.next_key)
        root.bind("<KeyPress-r>", self.restart_key)
        root.bind("<KeyPress-R>", self.restart_key)
        root.bind("<Escape>", lambda _event: root.destroy())
        root.report_callback_exception = self.fail
        root.after(25, self.initialize)

    def initialize(self):
        self.sim = Simulation(self.layouts, self.archive, self.study)
        self.choose(0)
        print(f"Live landing viewer ready with {len(self.cases)} trials", flush=True)
        self.root.after(25, self.tick)

    def choices_for(self, scene):
        return [index for index, case in enumerate(self.cases) if case.scene == scene]

    def select_scene(self, _event):
        self.choose(self.choices_for(self.scene_keys[self.scene_choice.current()])[0])

    def select_start(self, _event):
        indexes = self.choices_for(self.cases[self.index].scene)
        self.choose(indexes[self.start_choice.current()])

    def choose(self, index):
        if self.sim is None:
            return
        self.index = index % len(self.cases)
        case = self.cases[self.index]
        indexes = self.choices_for(case.scene)
        self.scene_choice.current(self.scene_keys.index(case.scene))
        self.start_choice.configure(values=[self.cases[i].label for i in indexes])
        self.start_choice.current(indexes.index(self.index))
        self.status.set("正在加载当前场景和起点…")
        self.root.update_idletasks()
        self.sim.start(case)
        self.paused = False
        self.pause_button.configure(text="暂停")
        self.deadline = perf_counter() + 1.4
        self.draw()
        self.root.focus_set()

    def toggle(self):
        if self.sim is None:
            return
        self.paused = not self.paused
        self.pause_button.configure(text="继续" if self.paused else "暂停")
        self.draw_status()
        self.root.focus_set()

    def toggle_key(self, _event):
        self.toggle()
        return "break"

    def previous_key(self, _event):
        self.choose(self.index - 1)
        return "break"

    def next_key(self, _event):
        self.choose(self.index + 1)
        return "break"

    def restart_key(self, _event):
        self.choose(self.index)
        return "break"

    def tick(self):
        start = perf_counter()
        delay = 35
        if not self.paused and start >= self.deadline:
            if self.sim.contact is None:
                for _ in range(2):
                    self.sim.advance()
                    if self.sim.contact is not None:
                        print(json.dumps({"scene": self.sim.scene, "seed": self.sim.case.seed,
                                          "steps": self.sim.steps, **self.sim.contact}), flush=True)
                        self.deadline = perf_counter() + 3.2
                        break
                self.draw()
                interval = 2 * self.sim.dt / SPEED
                delay = max(1, round(1000 * (interval - (perf_counter() - start))))
            elif self.autoplay.get():
                self.choose(self.index + 1)
        self.root.after(delay, self.tick)

    def draw(self):
        rgb, onboard = self.sim.frame()
        self.observer_image = ImageTk.PhotoImage(rgb)
        self.camera_image = ImageTk.PhotoImage(onboard.resize((172, 172), Image.Resampling.NEAREST))
        self.observer.configure(image=self.observer_image)
        self.camera.configure(image=self.camera_image)
        self.draw_map()
        self.draw_status()

    def draw_map(self):
        pad = self.sim.case.pad_xy

        def screen(position):
            x, y = position
            return 86 + 69 * (x - pad[0]), 86 - 69 * (y - pad[1])

        self.map.delete("flight")
        px, py = screen(pad)
        size = .25 * 69
        self.map.create_rectangle(px-size, py-size, px+size, py+size,
                                  outline="#f8b94d", width=2, tags="flight")
        points = [screen(point) for point in self.sim.route]
        if len(points) > 1:
            self.map.create_line(*[value for point in points for value in point],
                                 fill="#6aa9de", width=2, tags="flight")
        x, y = points[0]
        self.map.create_oval(x-4, y-4, x+4, y+4, outline="#f2f4f6", tags="flight")
        x, y = points[-1]
        self.map.create_oval(x-4, y-4, x+4, y+4, fill="#6aa9de", outline="", tags="flight")

    def draw_status(self):
        sim, case = self.sim, self.sim.case
        phase = "起点就绪" if sim.steps == 0 else "飞向降落垫"
        if sim.env.envs.dynamics.support[0].any():
            phase = "触地停稳中"
        if sim.contact is not None:
            phase = OUTCOMES.get(sim.contact["outcome"], sim.contact["outcome"])
        if self.paused:
            phase = "已暂停  ·  " + phase
        offset = np.linalg.norm(np.subtract(sim.position[:2], case.pad_xy))
        self.status.set(f"第 {self.index+1}/{len(self.cases)} 组   ·   {phase}   ·   "
                        f"仿真 {sim.steps * sim.dt:.2f} 秒   ·   高度 {sim.position[2]:.2f} 米   ·   "
                        f"离垫中心 {offset:.2f} 米")
        origin = ", ".join(f"{coordinate:.2f}" for coordinate in case.start)
        contact = sim.contact["first_contact_speed_m_s"] if sim.contact else None
        touch = f"   ·   触地速度 {contact:.2f} 米/秒" if contact is not None else ""
        self.details.set(f"种子 {case.seed}   ·   起点 (X, Y, Z) = ({origin}) 米{touch}")

    def fail(self, error_type, error, trace):
        import traceback
        traceback.print_exception(error_type, error, trace)
        self.paused = True
        self.status.set(f"场景运行失败  ·  {error}")

    def close(self):
        if self.sim is not None:
            self.sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Verified paper-era runtime directory")
    parser.add_argument("--study-dir", type=Path, required=True, help="Completed landing study directory")
    parser.add_argument("--check", action="store_true", help="Run all 13 trials without a desktop window")
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve(strict=True)
    study = args.study_dir.expanduser().resolve(strict=True)
    cases, layouts = load_cases(study)
    if args.check:
        check(cases, layouts, archive, study)
        return
    root = tk.Tk()
    viewer = Viewer(root, cases, layouts, archive, study)
    try:
        root.mainloop()
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
