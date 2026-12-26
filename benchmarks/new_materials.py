"""Stiff and tough composites from other materials: does a planner that remembers earlier searches need less work than MIT's NMO?

    python benchmarks/new_materials.py nmo --materials 101 102 103 104          # MIT's NMO from scratch on materials nobody tuned on (needs a GPU)
    python benchmarks/new_materials.py ours --budget 20                         # the planner with memory, on CPU cores: the main result
    python benchmarks/new_materials.py ours --budget 20 --device cuda           # the same on a GPU, one search at a time, for the elapsed time
    python benchmarks/new_materials.py known                                    # full tests of the designs that were best on average on earlier materials
    python benchmarks/new_materials.py scratch --seeds 0 --budget 150           # the planner without memory
    python benchmarks/new_materials.py again                                    # simulates the best designs of all runs a second time, on the CPU
    python benchmarks/new_materials.py summary                                  # work of each until it has what NMO has at its end

A material is a set of constants drawn inside the ranges published by Li et al. (`matengine/composites/materials.py`). Numbers from 101
upwards are for the comparison only; development uses smaller ones. 0 is the calibrated material, on which the planner never learned either.
On CPU cores several searches run side by side, so only their work counts, not their seconds. The stored searches on a GPU (`timed_*.npz`) hold
what was logged after every full test, without the designs.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from composites import OUT, Direct, Lab, Track, check, level, reach, runs, save_tracks, saved, say, start  # noqa: E402
from matengine.composites.designs import K, expand  # noqa: E402
from matengine.composites.evolution import hypervolume, rank_and_crowding  # noqa: E402
from matengine.composites.experience import Experience, Recall  # noqa: E402
from matengine.composites.materials import random_material  # noqa: E402
from matengine.composites.planner import FULL, MIDDLE, QUICK, UNIT, Search, _best_batch, simulate  # noqa: E402
from matengine.composites.simulator import Material  # noqa: E402
from matengine.composites.stiffness import youngs_modulus  # noqa: E402

FOLDER, NUMBERS = OUT / "new_materials", [101, 102, 103, 104, 0]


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
    """Searches on one material, one after another, on a GPU or on one CPU core. kind: ours, the planner with memory; scratch, the planner without
    memory; known, the memory without planner."""
    number, seeds, device, budget, kind = job
    torch.set_num_threads(1)
    experience, material = Experience.load(device=device), random_material(number) if number else Material()
    lab = Core(material) if device == "cpu" else Lab(int(device[-1]), material)
    if device != "cpu":
        check(Lab(int(device[-1])).tester(FULL))
        for test in (QUICK, MIDDLE):
            check(lab.tester(test), test, material)
    for s in seeds:
        search = Recall(s, experience, material=material, device=device) if kind == "ours" else Search(s, material=material, device=device) if kind == "scratch" else Known(experience, material)
        name = f"{kind} {number} {s}"
        file = f"{'timed' if kind == 'ours' and device != 'cpu' else kind}_{number}_{s}.npz"
        save_tracks(lab.race({name: search}, lambda n, t: t.spent() >= budget or (kind == "known" and t.count(FULL) == len(search.order)), report), FOLDER / file)


def one_after_another(jobs):
    for job in jobs:
        ours(job)


def load(kind, number):
    """(bits in the order they were tested, (stiffness, toughness), rows) of every run of `kind` on a material. A row after every batch: full
    simulations, all work in average full simulations, hypervolume in 1e15 N2/m4, seconds."""
    if kind in ("nmo", "scratch") and not number:                   # the calibrated material: the runs of `composites.py`
        name = "nmo" if kind == "nmo" else "ours"
        return [(x, f, c) for (_, x, f, _), c in zip([r for r in saved() if r[0].startswith(name)], runs()[name])]
    out = []
    for path in [*FOLDER.glob(f"{kind}_{number}.npz"), *sorted(FOLDER.glob(f"{kind}_{number}_*.npz"))]:
        with np.load(path) as d:
            for name in (k[:-6] for k in d.files if k.endswith(" curve")):
                c = d[name + " curve"]
                out.append((np.unpackbits(d[name + " x"], axis=1)[:, :K], d[name + " f"], np.c_[c[:, 0], c[:, 1:3].sum(1) / UNIT, c[:, 3] / 1e15, c[:, 4]]))
    return out


def curves(kind, number):
    return [rows for _, _, rows in load(kind, number)]


def fronts(kind, number):
    """Every run with the rows of its best designs after every batch; for NMO only at the end."""
    for x, f, rows in load(kind, number):
        rows = rows[-1:] if kind == "nmo" else rows
        yield x, f, rows, [np.flatnonzero(rank_and_crowding(f[:int(n)])[0] == 0) for n in rows[:, 0]]


def second_values():
    if not (FOLDER / "second.npz").exists():
        return {}
    with np.load(FOLDER / "second.npz") as d:
        return {(int(m), b.tobytes()): t for m, b, t in zip(d["material"], np.unpackbits(d["x"], axis=1)[:, :K], d["toughness"])}


def twice(kind, number, second):
    """The growth of the runs, judged by the second simulation of the designs that looked best at each time."""
    out = []
    for x, f, rows, steps in fronts(kind, number):
        t = np.array([second.get((number, b.tobytes()), np.nan) for b in x])
        out.append(np.c_[rows[:, :2], [hypervolume(np.c_[f[best, 0], t[best]]) / 1e15 for best in steps], rows[:, 3]])
    return out


def again(processes):
    """Simulates the best designs of all runs once more. A search picks designs whose simulation went well, so some of them owe their place to
    luck. The second value shows how much. NMO ran on a GPU, so the reference simulator on the CPU is the second opinion. The planner's own runs
    already used it; for their designs Young's moduli are one part in a million higher. That is as good as a GPU at sending a crack another way
    where chance decides, and changes nothing else."""
    second, todo = second_values(), {}
    for m in NUMBERS:
        material = random_material(m) if m else Material()
        nudged = replace(material, modulus=tuple(v * (1 + 1e-6) for v in material.modulus))
        for kind, other in (("nmo", material), ("ours", nudged)):
            for x, _, _, steps in fronts(kind, m):
                todo |= {(m, x[i].tobytes()): (FULL, x[i], other) for best in steps for i in best if (m, x[i].tobytes()) not in second}
    with ProcessPoolExecutor(processes, get_context("spawn")) as pool:
        for n, (k, (t, _)) in enumerate(zip(todo, pool.map(simulate, todo.values())), 1):
            second[k] = t
            if n % 20 == 0 or n == len(todo):
                say(f"{n} of {len(todo)} designs simulated again")
                np.savez_compressed(FOLDER / "second.npz", material=np.array([m for m, _ in second], np.int16), toughness=np.array(list(second.values())),
                                    x=np.packbits(np.array([np.frombuffer(b, np.uint8) for _, b in second]), axis=1))


def goal(base):
    """What the runs of another search have at their end, and the work at which their mean has it."""
    target = float(np.mean([level(c, min(c[-1, 1] for c in base)) for c in base]))
    return target, reach(base, target)


def compare(tracks, target, work):
    """When the runs of the planner are as good as another search that needed `work`: share of that work for each run, and a description."""
    hits, mean = [next((r for r in c if r[2] >= target), None) for c in tracks], reach(tracks, target)
    return [np.inf if h is None else h[1] / work for h in hits], {
        "runs": len(tracks), "work until the mean of the runs is as good": None if mean is None else round(mean, 1), "less work, %": None if mean is None else round(100 * (1 - mean / work), 2),
        "work of each run": [None if h is None else round(h[1], 1) for h in hits], "full simulations of each run": [None if h is None else int(h[0]) for h in hits],
        "seconds of each run": [None if h is None else round(h[3]) for h in hits],
        "hypervolume at 1 % of that work": round(float(np.mean([level(c, 0.01 * work) for c in tracks])), 3),
        "hypervolume at the end": round(float(np.mean([c[-1, 2] for c in tracks])), 3), "work at the end": round(min(c[-1, 1] for c in tracks), 1)}


def density(kind, number, work=np.inf):
    """How many designs are on the front of each run after some work, and how many of NMO's final designs one of them beats in both properties."""
    theirs, sizes, beaten = [f[rank_and_crowding(f)[0] == 0] for _, f, _ in load("nmo", number)], [], []
    for _, f, rows in load(kind, number):
        f = f[:int(max(rows[rows[:, 1] <= work, 0], default=0))]
        front = f[rank_and_crowding(f)[0] == 0] if len(f) else f
        sizes.append(len(front))
        beaten += [np.mean([(front >= p).all(1).any() for p in t]) for t in theirs]
    return {"designs on the front": sizes, "designs of NMO beaten in both properties, %": round(100 * float(np.mean(beaten)))}


def summary():
    """Work until each search has the hypervolume that NMO has at its end, against the work of NMO until its last improvement."""
    out, share, clock, ahead, second = {}, {}, {}, [], second_values()
    for number in NUMBERS:
        nmo, tracks, timed, known, scratch = (curves(kind, number) for kind in ("nmo", "ours", "timed", "known", "scratch"))
        target, work = goal(nmo)
        seconds = float(np.mean([level(c, work, 3) for c in nmo]))
        row = out[f"material {number}" if number else "calibrated material"] = {"NMO": {
            "runs": len(nmo), "hypervolume at the end": round(target, 3), "work until its last improvement": round(work, 1),
            "seconds until then": round(seconds) if np.isfinite(seconds) else None, "work until 99 % of its hypervolume": round(reach(nmo, 0.99 * target), 1),
            "hypervolume at 1 % of its work": round(float(np.mean([level(c, 0.01 * work) for c in nmo])), 3)}}
        for name, c in (("planner with memory", tracks), ("planner with memory, on a GPU", timed), ("memory without planner", known), ("planner without memory", scratch)):
            if c:
                share.setdefault(name, {})[number], row[name] = compare(c, target, work)
        row["NMO"]["designs on its front"] = [len(steps[-1]) for _, _, _, steps in fronts("nmo", number)]
        if number:
            with np.load(FOLDER / f"nmo_{number}.npz") as d:
                row["NMO"]["share of its time that goes into its networks, %"] = round(100 * float(np.divide(*d[f"nmo {number} curve"][-1, [5, 4]])))
        if tracks:
            row["planner with memory"]["after 1 % of NMO's work"], row["planner with memory"]["at the end"] = density("ours", number, 0.01 * work), density("ours", number)
        if scratch and row["planner without memory"]["work until the mean of the runs is as good"]:
            row["planner without memory"]["when as good"] = density("scratch", number, row["planner without memory"]["work until the mean of the runs is as good"])
        if tracks and known:
            ahead.append(row["planner with memory"]["hypervolume at the end"] / row["memory without planner"]["hypervolume at the end"])
        if timed and np.isfinite(seconds):                          # elapsed time, both alone on a T4 GPU
            hits = [next((r[3] for r in c if r[2] >= target), np.inf) for c in timed]
            clock[number] = [h / seconds for h in hits]
            middle = np.median(clock[number])
            row["planner with memory, on a GPU"]["less time than NMO, median run, %"] = round(100 * (1 - middle), 2) if np.isfinite(middle) else None
        if tracks and second:                                       # both judged by the second simulation of their best designs
            end = float(np.mean([c[-1, 2] for c in twice("nmo", number, second)]))
            name = "planner with memory, second simulation"
            share.setdefault(name, {})[number], row[name] = compare(twice("ours", number, second), end, work)
            row["NMO"]["hypervolume at the end, second simulation"] = round(end, 3)
        if tracks and not number:
            row["planner with memory against NSGA-II after 20,000 simulations"] = compare(tracks, *goal(runs()["nsga2"]))[1]
    rng = np.random.default_rng(0)
    for name, parts in share.items():                               # median over runs, then over materials; resampled in both
        numbers = list(parts)
        draws = [np.median([np.median(rng.choice(parts[m], len(parts[m]))) for m in rng.choice(numbers, len(numbers))]) for _ in range(4000)]
        middle, *interval = [None if not np.isfinite(q) else round(100 * (1 - q), 2)
                             for q in (np.median([np.median(v) for v in parts.values()]), *np.quantile(draws, [0.975, 0.025], method="nearest"))]
        out[f"all materials, {name}"] = {
            "less work than NMO in the median run of the median material, %": middle, "95 % interval": interval,
            "runs that save at least 99 %": f"{sum(np.sum(np.array(v) <= 0.01) for v in parts.values())} of {sum(len(v) for v in parts.values())}"}
    if ahead:
        out["all materials, planner with memory"]["higher at the end than the memory without planner, mean, %"] = round(100 * (float(np.mean(ahead)) - 1), 1)
    if clock:
        out["elapsed time, planner with memory"] = {
            "less than NMO in the median run of the median material, %": round(100 * (1 - np.median([np.median(v) for v in clock.values()])), 2),
            "runs that save at least 99 %": f"{sum(np.sum(np.array(v) <= 0.01) for v in clock.values())} of {sum(len(v) for v in clock.values())}"}
    (FOLDER / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["nmo", "ours", "known", "scratch", "again", "summary"])
    ap.add_argument("--materials", type=int, nargs="+", help="default: 101 to 104, and for ours also 0, the calibrated material")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="for ours and scratch")
    ap.add_argument("--budget", type=float, help="full simulations per run of nmo (default 5000), or work per run of ours in average full simulations (default 25)")
    ap.add_argument("--hours", type=float, default=3.3, help="nmo stops and saves after this time")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="for ours, known and scratch; nmo always needs a GPU")
    ap.add_argument("--processes", type=int, default=os.cpu_count(), help="searches side by side on the CPU")
    ap.add_argument("--gpus", type=int, default=2)
    a = ap.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if a.task in ("summary", "again"):
        return summary() if a.task == "summary" else again(a.processes)
    context, budget = get_context("spawn"), a.budget or {"nmo": 5000, "known": np.inf}.get(a.task, 25)
    materials, seeds = a.materials or NUMBERS[:4 if a.task in ("nmo", "scratch") else 5], [0] if a.task == "known" else a.seeds
    if a.task == "nmo":
        jobs = [context.Process(target=nmo, args=(m, i % a.gpus, budget, a.hours)) for i, m in enumerate(materials)]
        for j in jobs:
            j.start()
        for j in jobs:
            j.join()
        sys.exit(any(j.exitcode for j in jobs))
    if a.device == "cuda":                                          # one search at a time on each GPU, so that its elapsed time means something
        jobs = [[(m, seeds, f"cuda:{g}", budget, a.task) for m in materials[g::a.gpus]] for g in range(a.gpus)]
    else:
        jobs = [[(m, [s], "cpu", budget, a.task)] for s in seeds for m in materials]
    with ProcessPoolExecutor(a.gpus if a.device == "cuda" else a.processes, context) as pool:
        list(pool.map(one_after_another, jobs))


if __name__ == "__main__":
    main()
