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


def poses():
    from mit_example import OUT, PROBE, segment, shape
    from matengine.lab.contacts import is_valid
    d = json.loads(OUT.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), layout="constrained")
    for ax, key, name in zip(axes, ("contacts of the network", "our contacts"), ("MIT's network", "ours")):
        for p in d["panels"]:
            film, x, y = shape(p["column"], p["row"], p["phase"]), 122 * p["column"] - 34, 122 * p["row"] - 34
            ax.imshow(np.where(film, 1.0, np.nan), extent=(x, x + 200, y + 200, y), cmap="Greys", vmin=0, vmax=5.5, interpolation="nearest")
            for c in p[key]:
                good, s = is_valid(film, c, PROBE), segment(np.array(c))
                ax.plot(x + s[[0, 2]], y + s[[1, 3]], color=BLUE if good else "#c62828", lw=1.6 if good else 2.2, ls="-" if good else (0, (2, .8)))
        ax.set_xlim(0, 755)
        ax.set_ylim(760, 0)
        ax.axis("off")
        ax.set_title(f"{'This work' if name == 'ours' else name}: {d[name]['invalid']} of {d[name]['contacts']} invalid", pad=8, fontsize=11)
    lines = [plt.Line2D([], [], color=BLUE, lw=1.6, label="valid contact"), plt.Line2D([], [], color="#c62828", lw=2.2, ls=(0, (2, .8)), label="contact that leaves the film")]
    fig.legend(handles=lines, frameon=False, loc="outside lower center", ncols=2)
    fig.savefig(ROOT / "docs/img/contacts.png", bbox_inches="tight", pad_inches=0.08)


def composites():
    from composites import runs
    data = runs()
    series = [("nsga2", "NSGA-II", AQUA), ("nmo", "MIT's NMO", ORANGE), ("ours", "This work", BLUE)]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    for key, label, color in series:
        curves = data[key]
        if not curves:
            continue
        for c in curves:
            ax.step(c[:, 1], c[:, 2], where="post", color=color, lw=1, alpha=.3)
        work = np.geomspace(max(c[0, 1] for c in curves), min(c[-1, 1] for c in curves), 400)
        mean = np.mean([c[np.searchsorted(c[:, 1], work + 1e-9, side="right") - 1, 2] for c in curves], 0)
        ax.plot(work, mean, color=color, lw=2.5, label=f"{label}, mean of {len(curves)} runs", solid_capstyle="round")
        if key == "nsga2":
            ax.axhline(mean[-1], color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
            ax.text(1500, mean[-1] + .03, "NSGA-II's final level", color=MUTED, fontsize=9, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(4, 25000)
    ax.set_ylim(0)
    ax.set_xticks([5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 20000], ["5", "10", "20", "50", "100", "200", "500", "1,000", "2,000", "5,000", "20,000"])
    ax.minorticks_off()
    ax.set_xlabel("Simulation work, in average full simulations (cheap tests included)")
    ax.set_ylabel("Area under the best trade-offs (10$^{15}$ N$^2$/m$^4$)")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Search for stiff and tough composites", pad=12)
    fig.savefig(ROOT / "docs/img/composites.png")


def new_materials():
    from composites import level, reach
    from new_materials import curves
    work, lines = np.geomspace(0.04, 100, 600), {}                  # in % of the work of NMO
    for number in (0, 101, 102, 103, 104):
        nmo = curves("nmo", number)
        end = min(c[-1, 1] for c in nmo)
        target = np.mean([level(c, end) for c in nmo])
        for kind in ("nmo", "known", "ours"):
            tracks = curves(kind, number)
            if tracks:
                y = np.mean([level(c, work / 100 * reach(nmo, target)) for c in tracks], 0) / target
                lines.setdefault(kind, []).append(np.where(work / 100 * reach(nmo, target) <= min(c[-1, 1] for c in tracks), y, np.nan))
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    ax.axhline(1, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.axvline(1, color=MUTED, lw=1.5, ls=(0, (2, 3)), zorder=1)
    for kind, label, color in (("ours", "This work, planner with memory", BLUE), ("known", "The memory without planner", MUTED), ("nmo", "MIT's NMO", ORANGE)):
        for y in lines[kind] if kind != "known" else []:
            ax.step(work, y, where="post", color=color, lw=1, alpha=.35)
        n = np.isfinite(lines[kind]).all(0)
        ax.step(work[n], np.mean(lines[kind], 0)[n], where="post", color=color, lw=2.5 if kind != "known" else 1.5, label=label)
    ax.set_xscale("log")
    ax.set_xlim(0.04, 110)
    ax.set_ylim(0)
    ax.text(1.06, .03, "1 % of NMO's work", color=MUTED, fontsize=9)
    ax.text(.043, 1.02, "What NMO has at its end", color=MUTED, fontsize=9, va="bottom")
    ax.set_xticks([.1, .2, .5, 1, 2, 5, 10, 20, 50, 100], ["0.1", "0.2", "0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Simulation work in % of what NMO needed on the same material (cheap tests included)")
    ax.set_ylabel("Area under the best trade-offs, NMO's end = 1")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Search on five materials that the memory does not know", pad=24)
    ax.text(0, 1.025, "Thick: mean of the five materials. Thin: each material, for this work the mean of its searches.", transform=ax.transAxes, color=MUTED, fontsize=9)
    fig.savefig(ROOT / "docs/img/new_materials.png")


if __name__ == "__main__":
    (ROOT / "docs/img").mkdir(parents=True, exist_ok=True)
    recipes()
    experiments()
    poses()
    if (ROOT / "results/composites/summary.json").exists():
        composites()
    if (ROOT / "results/composites/new_materials/summary.json").exists():
        new_materials()
