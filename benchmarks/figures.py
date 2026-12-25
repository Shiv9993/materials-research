"""Draws the figures of docs/REPORT.md from the saved results: python benchmarks/figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 200, "savefig.facecolor": "white"})


def recipes():
    d = json.loads((ROOT / "results/synthesis/summary.json").read_text())["same training data as DiffSyn"]["all test materials"]
    names = {"wsd": "Distance to published recipes", "crps": "CRPS", "err Si/Al": "Si/Al", "err Al/P": "Al/P", "err Si/Ge": "Si/Ge", "err Si/B": "Si/B",
             "err Na/T": "Na", "err K/T": "K", "err OH/T": "OH", "err F/T": "F", "err H2O/T": "Water", "err sda1/T": "Template", "err cryst_temp": "Temperature",
             "err cryst_time": "Time"}
    keys = list(names)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
    y = np.r_[0, 1, np.arange(3, 15)]
    for k, v in zip(keys, y):
        low, high = d[k]["interval_95"]
        ax.plot([low, high], [v, v], color=BLUE, lw=2, solid_capstyle="round", alpha=.45)
        ax.plot(d[k]["change_percent"], v, "o", ms=8, color=BLUE, mec="white", mew=1.5)
    ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.text(1.5, 2, "DiffSyn = 0", ha="left", va="center", color=MUTED, fontsize=9)
    ax.set_yticks(y, [names[k] for k in keys], color=INK)
    ax.text(-0.29, 2.0, "Error of the mean of", transform=ax.get_yaxis_transform(), color=MUTED, va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(-60, 80)
    ax.set_xlabel("Change against DiffSyn in %, with 95 % interval (left is better)")
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("Recipe errors on 372 unseen materials", pad=12)
    fig.savefig(ROOT / "docs/img/recipes.png")


def experiments():
    d = json.loads((ROOT / "results/lab/experiments.json").read_text())
    order = [("p3ht", "Conductive\npolymer*"), ("agnp", "Silver\nnanoparticles*"), ("autoam", "3D-printed\nlines"), ("perovskite", "Perovskite\nstability"), ("crossed_barrel", "Crossed\nbarrels")]
    series = [("ours", "This work", BLUE), ("MIT GP", "MIT, Gaussian process", ORANGE), ("MIT RF", "MIT, random forest", AQUA)]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    for j, (key, label, color) in enumerate(series):
        v = [d[k][key]["mean"] for k, _ in order]
        bars = ax.bar(np.arange(len(order)) + (j - 1) * .26, v, .24, color=color, label=label)
        ax.bar_label(bars, [f"{q:.0f}" for q in v], padding=2, color=INK, fontsize=9)
    ax.set_xticks(range(len(order)), [n for _, n in order], color=INK)
    ax.set_ylabel("Experiments (mean of 50 runs)")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Experiments needed to find 80 % of the best materials", pad=12)
    fig.text(.01, -.045, "* used to choose the settings of this work; the other three data sets were not.", color=MUTED, fontsize=9)
    fig.savefig(ROOT / "docs/img/experiments.png", bbox_inches="tight")


if __name__ == "__main__":
    (ROOT / "docs/img").mkdir(parents=True, exist_ok=True)
    recipes()
    experiments()
