"""Stiff and tough composites from other materials: does a planner that remembers earlier searches need less work than MIT's NMO?

    python benchmarks/new_materials.py nmo --materials 101 102 103 104          # MIT's NMO from scratch on materials nobody tuned on (needs a GPU)
    python benchmarks/new_materials.py ours --seeds 0 1 2 3 4                   # the planner with memory on the same materials and on the calibrated one
    python benchmarks/new_materials.py ours --seeds 0 1 2 3 4 --device cuda     # the same on a GPU, one search at a time, for the elapsed time
    python benchmarks/new_materials.py known                                    # full tests of the designs that were best on average on earlier materials
    python benchmarks/new_materials.py summary                                  # work of each until it has what NMO has at its end

A material is a set of constants drawn inside the ranges published by Li et al. (`matengine/composites/materials.py`). Numbers from 101
upwards are for the comparison only; development uses smaller ones.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from composites import OUT, UNIT, Direct, Lab, Track, check, level, reach, runs, save_tracks, say, start  # noqa: E402
from matengine.composites.designs import expand  # noqa: E402
from matengine.composites.experience import Experience, Recall  # noqa: E402
from matengine.composites.materials import random_material  # noqa: E402
from matengine.composites.planner import FULL, MIDDLE, QUICK, _best_batch, simulate  # noqa: E402
from matengine.composites.simulator import Material  # noqa: E402
from matengine.composites.stiffness import youngs_modulus  # noqa: E402

FOLDER = OUT / "new_materials"


def nmo(number, device, budget, hours):
    """One run of NMO on one material. The simulator is checked on the calibrated material first, then with the new constants."""
    from matengine.composites.nmo import nmo as search
    material, begin, last, tracks = random_material(number), time.time(), [time.time()], {}
    check(Lab(device).tester(FULL))
    lab, name = Lab(device, material), f"nmo {number}"
    check(lab.tester(QUICK), QUICK, material)

    def save():
        if tracks[name].curve:
            save_tracks(tracks, FOLDER / f"nmo_{number}.npz")

    def report(name, track):
        n = track.count(FULL)
        if n % 100 == 0:
            say(f"{name}: {n} simulations, hypervolume {track.curve[-1][3] / 1e15:.4f}e15, {(time.time() - begin) / 3600:.2f} h")
        if time.time() - last[0] > 600:
            last[0] = time.time()
            save()

    run = Direct(search(start(number), budget, seed=number, device=f"cuda:{device}"), lambda p: youngs_modulus(p, material))
    lab.race({name: run}, lambda n, t: tracks.setdefault(n, t) is None or t.count(FULL) >= budget or time.time() - begin > hours * 3600, report)
    save()
    say(f"{name} finished after {tracks[name].count(FULL)} simulations and {(time.time() - begin) / 3600:.2f} h, hypervolume {tracks[name].curve[-1][3] / 1e15:.4f}e15")


class Core:
    """What `Lab` does on a GPU, on one CPU core."""

    def __init__(self, material):
        self.material = material

    def race(self, searches, stop, report=None):
        tracks = {}
        for name, search in searches.items():
            track = tracks[name] = Track(search)
            while not stop(name, track):
                test, x = track.ask()
                r = np.array([simulate((test, b, self.material)) for b in x])
                cost = track.cost.setdefault(test, [0, 0.0])
                cost[0] += len(x)
                cost[1] += r[:, 1].sum()
                track.tell(r[:, 0])
                if test == FULL:
                    track.curve.append(track.row())
                    if report:
                        report(name, track)
        return tracks


class Known:
    """The memory without a planner: full tests, one by one, of the designs that together were best on the average earlier material."""

    def __init__(self, experience, material, n=12):
        self.x, e = experience.designs, youngs_modulus(expand(experience.designs), material)
        table = experience.quick + experience.basis.T * np.sqrt(experience.basis.shape[1] - 1)      # one row per earlier material, without its level
        self.order = _best_batch(e, table, np.empty((0, 2)), n)
        self.e, self.done = e[self.order], []

    def __iter__(self):
        return ((FULL, self.x[[i]]) for i in self.order)

    def tell(self, toughness):
        self.done += list(toughness)

    @property
    def results(self):
        n = len(self.done)
        return self.x[self.order[:n]], np.c_[self.e[:n], self.done]


def report(name, track):
    row = track.curve[-1]
    say(f"{name}: {track.count(FULL)} full simulations, all work {track.spent():.1f}, hypervolume {row[3] / 1e15:.4f}e15, {row[4]:.0f} s, planning {row[5]:.0f} s")


def ours(job):
    """Searches with the memory on one material, one after another, on a GPU or on one CPU core. Without `plan`: the memory alone."""
    number, seeds, device, budget, plan = job
    torch.set_num_threads(1)
    experience, material, kind = Experience.load(device=device), random_material(number) if number else Material(), "ours" if plan else "known"
    if device == "cpu":
        lab = Core(material)
    else:
        lab, kind = Lab(int(device[-1]), material), kind + "_gpu"
        for test in (QUICK, MIDDLE, FULL):
            check(lab.tester(test), test, material)
    for s in seeds:
        search = Recall(s, experience, material=material, device=device) if plan else Known(experience, material)
        name = f"{kind} {number} {s}"
        save_tracks(lab.race({name: search}, lambda n, t: t.spent() >= budget or (not plan and t.count(FULL) == len(search.order)), report), FOLDER / f"{kind}_{number}_{s}.npz")


def on_gpu(jobs):
    for job in jobs:
        ours(job)


def curves(kind, number):
    """Growth of every run of `kind` on a material: full simulations, all work in average full simulations, hypervolume in 1e15 N2/m4, seconds."""
    if kind == "nmo" and not number:
        return runs()["nmo"]                                        # the calibrated material: the runs of `composites.py`
    out = []
    for path in [*FOLDER.glob(f"{kind}_{number}.npz"), *sorted(FOLDER.glob(f"{kind}_{number}_*.npz"))]:
        with np.load(path) as f:
            out += [np.c_[c[:, 0], c[:, 1:3].sum(1) / UNIT, c[:, 3] / 1e15, c[:, 4]] for c in (f[k] for k in f.files if k.endswith(" curve"))]
    return out


def summary():
    """Work until each search has the hypervolume that NMO has at its end, against the work of NMO until its last improvement."""
    out, share = {}, {}
    for number in [101, 102, 103, 104, 0]:
        nmo = curves("nmo", number)
        target = float(np.mean([c[-1, 2] for c in nmo]))
        last, most = reach(nmo, target), reach(nmo, 0.99 * target)
        row = out[number] = {"NMO": {"runs": len(nmo), "hypervolume": round(target, 3), "work": round(min(c[-1, 1] for c in nmo), 1),
                                     "work until its last improvement": round(last, 1), "work until 99 % of its hypervolume": round(most, 1)}}
        for kind, name in (("ours", "planner with memory"), ("ours_gpu", "the same on a GPU"), ("known", "memory without planner")):
            tracks = curves(kind, number)
            if not tracks:
                continue
            hits = [next((r for r in c if r[2] >= target), None) for c in tracks]
            mean = reach(tracks, target)
            share.setdefault(name, {})[number] = [np.inf if h is None else h[1] / last for h in hits]
            row[name] = {"work at which the mean of the runs gets there": None if mean is None else round(mean, 1), "work of each run": [None if h is None else round(h[1], 1) for h in hits],
                         "seconds of each run": [None if h is None else round(h[3]) for h in hits], "full simulations of each run": [None if h is None else int(h[0]) for h in hits],
                         "work spent": round(min(c[-1, 1] for c in tracks), 1), "less work than NMO, %": None if mean is None else round(100 * (1 - mean / last), 2),
                         "hypervolume at the end": round(float(np.mean([c[-1, 2] for c in tracks])), 3),
                         "hypervolume at 1 % of the work of NMO": round(float(np.mean([level(c, 0.01 * last) for c in tracks])), 3)}
    rng = np.random.default_rng(0)
    for name, parts in share.items():                               # median over runs, then over materials; resampled in both
        numbers = list(parts)
        draws = [np.median([np.median(rng.choice(parts[m], len(parts[m]))) for m in rng.choice(numbers, len(numbers))]) for _ in range(4000)]
        out[f"{name}: all materials"] = {"less work than NMO in the median run of the median material, %": round(100 * (1 - np.median([np.median(v) for v in parts.values()])), 2),
                                         "95 % interval": [None if not np.isfinite(q) else round(100 * (1 - q), 2) for q in np.quantile(draws, [0.975, 0.025], method="nearest")],
                                         "runs that save at least 99 %": f"{sum(np.sum(np.array(v) <= 0.01) for v in parts.values())} of {sum(len(v) for v in parts.values())}"}
    (FOLDER / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["nmo", "ours", "known", "summary"])
    ap.add_argument("--materials", type=int, nargs="+", help="default: 101 to 104, and for ours also 0, the calibrated material")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="for ours")
    ap.add_argument("--budget", type=float, help="full simulations per run of nmo (default 5000), or work per run of ours in average full simulations (default 25)")
    ap.add_argument("--hours", type=float, default=3.3, help="nmo stops and saves after this time")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="for ours and known; nmo always needs a GPU")
    ap.add_argument("--processes", type=int, default=os.cpu_count(), help="searches side by side on the CPU")
    ap.add_argument("--gpus", type=int, default=2)
    a = ap.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if a.task == "summary":
        return summary()
    context, budget = get_context("spawn"), a.budget or {"nmo": 5000, "ours": 25, "known": np.inf}[a.task]
    materials, seeds = a.materials or [101, 102, 103, 104] + [0] * (a.task != "nmo"), a.seeds if a.task == "ours" else [0]
    if a.task == "nmo":
        jobs = [context.Process(target=nmo, args=(m, i % a.gpus, budget, a.hours)) for i, m in enumerate(materials)]
        for j in jobs:
            j.start()
        for j in jobs:
            j.join()
        sys.exit(any(j.exitcode for j in jobs))
    if a.device == "cuda":                                          # one search at a time on each GPU, so that its elapsed time means something
        with context.Pool(a.gpus) as pool:
            for r in [pool.apply_async(on_gpu, ([(m, seeds, f"cuda:{g}", budget, a.task == "ours") for m in materials[g::a.gpus]],)) for g in range(a.gpus)]:
                r.get()
    else:
        with context.Pool(a.processes) as pool:
            pool.map(ours, [(m, [s], "cpu", budget, a.task == "ours") for s in seeds for m in materials], chunksize=1)


if __name__ == "__main__":
    main()
