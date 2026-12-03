"""Plot rolling training success from the ordered simulation episode ledger."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rolling_success(events):
    window = deque(maxlen=100)
    previous = -1
    for row in events:
        steps = int(row.get("training_collection_steps") or row["agent_steps"])
        if steps < previous:
            raise ValueError("Episode ledger is out of interaction order")
        previous = steps
        window.append(row["outcome"] == "settled")
        yield {"agent_steps": steps, "round": int(row["round"]), "teacher_share": float(row["teacher_share"]),
               "window_successes": sum(window), "window_count": len(window),
               "training_success_rate_last_100": sum(window) / 100 if len(window) == 100 else ""}


def plot(series, output, rounds):
    points = {row["agent_steps"]: row["training_success_rate_last_100"] for row in series if row["window_count"] == 100}
    if not points:
        raise ValueError("At least 100 finished training episodes are needed")
    x = np.array(list(points)) / 1000
    y = np.array(list(points.values())) * 100
    limits = [min(23., x[0])] + [
        (row.get("training_collection_steps") or row["agent_steps"]) / 1000 for row in rounds
    ]
    if x[-1] > limits[-1]:
        raise ValueError("Episode log extends beyond the final collection boundary")
    shares = [row.get("teacher_share", 1.) * 100 for row in rounds]

    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 11,
                         "text.color": "#203035", "axes.labelcolor": "#203035"})
    fig, (ax, assist) = plt.subplots(2, 1, sharex=True, figsize=(10.5, 6.25), facecolor="white",
                                    gridspec_kw={"height_ratios": (4.2, 1.25)})
    fig.subplots_adjust(left=.115, right=.961, top=.796, bottom=.184, hspace=.18)
    fig.text(.115, .922, "纠偏模型的训练成功率", fontsize=22, weight="bold")
    fig.text(.116, .867, "最近 100 个结束的训练采样回合  ·  同一接地停稳标准", fontsize=12, color="#52666a")
    for panel in (ax, assist):
        panel.spines[["top", "left", "right"]].set_visible(False)
        panel.spines["bottom"].set_color("#bdcdd0")
        panel.tick_params(length=0, pad=6, labelcolor="#52666a")
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#e1e8e9")
        panel.set_xlim(limits[0], limits[-1] + .8)
        panel.axvspan(limits[0], limits[1], color="#d6923b", alpha=.10, lw=0)
        for boundary in limits[1:-1]:
            panel.axvline(boundary, color="#d1dbdc", lw=.8, ls=(0, (3, 3)), zorder=0)

    color = "#176b59"
    ax.step(np.r_[x, limits[-1]], np.r_[y, y[-1]], where="post", color=color, lw=2.6)
    ax.plot(limits[-1], y[-1], marker="o", ms=6.5, color=color)
    ax.annotate(f"{int(round(y[-1]))}/100", (limits[-1], y[-1]), xytext=(-9, -15), textcoords="offset points",
                ha="right", va="top", fontsize=12, weight="bold", color=color)
    ax.text((limits[0] + limits[1]) / 2, 74, "参考控制器采集示范", ha="center", color="#766347", fontsize=9.5)
    ax.set(ylabel="训练成功率（%）", ylim=(0, 107), yticks=[0, 25, 50, 75, 100])

    assist.stairs(shares, limits, baseline=None, lw=2, color="#8b5538")
    for value, left, right in zip(shares, limits, limits[1:]):
        assist.text((left + right) / 2, value + 10, f"{int(value)}%", fontsize=9, ha="center", color="#8b5538")
    assist.set(ylim=(-7, 121), yticks=[0, 50, 100], ylabel="参考动作\n混合比例",
               xlabel="累计训练采样的仿真交互（千步）")
    fig.text(.116, .065, "曲线统计更新前的采样回合。参考控制器辅助比例随采样阶段变化。", fontsize=10, color="#52666a")
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("rounds", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.episodes.open() as stream:
        series = list(rolling_success(csv.DictReader(stream)))
    plot(series, args.figure, json.loads(args.rounds.read_text()))
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(series[0]))
        writer.writeheader()
        writer.writerows(series)


if __name__ == "__main__":
    main()
