"""Stiff and tough composites: how many full fracture simulations does a search need? Everything runs on the same simulator (needs a GPU).

    python benchmarks/composites.py nsga2 --seeds 0 1 2 3                               # MIT's modified NSGA-II, 20,000 simulations each
    python benchmarks/composites.py nmo --seeds 0 1 2 3                                 # MIT's network-guided search (NMO)
    python benchmarks/composites.py ours --seeds 0 1 2 3 4 5 6 7 8 9 --processes 4      # this package, for the work of 280 full simulations
    python benchmarks/composites.py ours --seeds 10 11 12 13 14 15 16 17 18 19 --alone  # the same, one search at a time, for the elapsed time
    python benchmarks/composites.py summary                  # simulation work each method needs to reach the others' results
    python benchmarks/composites.py library                  # simulates the best designs of all runs again on the CPU -> models/composites.npz

Settings of the planner were chosen on seeds from 100 upwards. Seeds 0 to 9 are for the comparison only.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matengine.composites.designs import expand, random_designs  # noqa: E402
from matengine.composites.evolution import Archive, best_first, hypervolume, offspring, rank_and_crowding  # noqa: E402
from matengine.composites.planner import FULL, UNIT  # noqa: E402
from matengine.composites.simulator import Material, tensile_test  # noqa: E402
from matengine.composites.stiffness import youngs_modulus  # noqa: E402

M = Material()
OUT = Path(os.environ.get("MATENGINE_RESULTS", Path(__file__).resolve().parents[1] / "results" / "composites"))
# toughness in MPa of twelve random designs from the reference simulator (matengine/composites/simulator.py), for the start-up check
CHECK = np.array([.592, .872, 1.067, 1.554, 1.040, 1.405, 1.073, .843, .384, .670, .502, .792])


def say(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def check(tester, test=FULL, material=M):
    """The GPU must agree with the reference simulator before any result counts. The slow full test is compared with stored values of the
    calibrated material, the others with the simulator itself."""
    if test == FULL and material != M:
        raise ValueError("the stored values of the full test hold for the calibrated material only")
    x = random_designs(12, np.random.default_rng(0))
    x = x[np.argsort(expand(x).mean((1, 2)))]
    reference = CHECK if test == FULL else np.array([tensile_test(test.build(p), test.material(material), every=test.every)[0] / 1e6 for p in expand(x)])
    error = np.abs(np.log(tester.run(expand(x)) / 1e6 / reference))
    say(f"check of {test} against the reference simulator: median deviation {np.median(error):.2%}, largest {error.max():.2%}, {(error < .01).sum()} of 12 within 1 %")
    if np.median(error) > 0.02 or test == FULL and error.max() > 0.2:       # a rounding difference can send a crack another way
        raise RuntimeError("the GPU simulator disagrees with the reference")
    tester.work = 0


def start(seed):
    """The ten random designs every search of this seed begins with."""
    return random_designs(10, np.random.default_rng([seed, 7]))


class Direct:
    """Gives a generator that asks for (stiffness, toughness) the same interface as `planner.Search`; every test is a full one."""

    def __init__(self, generator, stiffness):
        self.generator, self.stiffness, self.archive = generator, stiffness, Archive()

    def __iter__(self):
        self.x = next(self.generator)
        while True:
            yield FULL, self.x
            try:
                self.x = self.generator.send(self.f)
            except StopIteration:
                return

    def tell(self, toughness):
        self.f = np.c_[self.stiffness(expand(self.x)), toughness]
        self.archive.add(self.x, self.f)

    @property
    def results(self):
        return self.archive.x, self.archive.f


class Track:
    """One search in a race: its growth curve and what it cost."""

    def __init__(self, search):
        self.search, self.steps, self.curve, self.cost, self.begin, self.thinking = search, iter(search), [], {}, time.time(), 0.0

    def ask(self):
        begin = time.time()
        try:
            return next(self.steps)
        finally:
            self.thinking += time.time() - begin

    def tell(self, toughness):
        begin = time.time()
        self.search.tell(toughness)
        self.thinking += time.time() - begin

    def count(self, test):
        return self.cost.get(test, [0, 0])[0]

    def row(self):
        """(full tests, element-steps in full tests, element-steps in cheaper tests, hypervolume, seconds, seconds spent on planning)"""
        x, f = self.search.results
        cheap = sum(c[1] for t, c in self.cost.items() if t != FULL)
        return [len(x), self.cost.get(FULL, [0, 0])[1], cheap, hypervolume(f), time.time() - self.begin, self.thinking]

    def spent(self):
        """All work so far, in average full simulations of NSGA-II."""
        return sum(work for _, work in self.cost.values()) / UNIT


class Lab:
    """GPU testers shared by searches that run side by side, so that small batches still fill the GPU."""

    def __init__(self, device=0, material=M):
        self.device, self.material, self.testers = device, material, {}

    def tester(self, test):
        if test not in self.testers:
            from matengine.composites.gpu import ToughnessTester
            area = np.prod(test.build(np.ones((20, 20), np.uint8)).shape)
            self.testers[test] = ToughnessTester(test.material(self.material), slots=int(np.clip(128 * 32000 / area, 128, 512)), every=test.every,
                                                 device=self.device, build=test.build)
        return self.testers[test]

    def race(self, searches, stop, report=None):
        """Run {name: search} until `stop(name, track)` is true for each. Returns {name: Track}."""
        tracks, waiting = {n: Track(s) for n, s in searches.items()}, {}

        def advance(name):
            track = tracks[name]
            if stop(name, track):
                return
            try:
                test, x = track.ask()
            except StopIteration:
                return
            waiting[name] = [test, np.full(len(x), np.nan)]
            for i, p in enumerate(expand(x)):
                self.tester(test).submit((name, i), p)

        for name in tracks:
            advance(name)
        while waiting:
            for test, tester in list(self.testers.items()):
                for (name, i), toughness, strain in tester.poll():
                    waiting[name][1][i] = toughness
                    cost = tracks[name].cost.setdefault(test, [0, 0.0])
                    cost[0] += 1
                    cost[1] += strain / (test.rate * tester.dt) * tester.shape[0] * tester.shape[1]
            for name in [n for n, w in waiting.items() if np.isfinite(w[1]).all()]:
                test, toughness = waiting.pop(name)
                tracks[name].tell(toughness)
                if test == FULL:
                    tracks[name].curve.append(tracks[name].row())
                    if report:
                        report(name, tracks[name])
                advance(name)
        return tracks


def nsga2(seed, device, budget, hours, population=100):
    """MIT's modified NSGA-II (their mutation operator and hash table). Steady state: a new design starts as soon as one finishes."""
    from matengine.composites.gpu import ToughnessTester
    tester, begin = ToughnessTester(M, device=device), time.time()
    check(tester)
    rng, archive, stiffness = np.random.default_rng(seed), Archive(), {}
    first = start(seed)
    seen, P, F, launched, saved = {b.tobytes() for b in first}, np.empty((0, first.shape[1]), np.uint8), np.empty((0, 2)), 0, time.time()

    def launch(x):
        for b, p, e in zip(x, expand(x), youngs_modulus(expand(x), M)):
            stiffness[b.tobytes()] = e
            tester.submit(b.tobytes(), p)
        return len(x)

    def save():
        np.savez_compressed(OUT / f"nsga2_{seed}.npz", x=np.packbits(archive.x, axis=1), f=archive.f, work=tester.work, seconds=time.time() - begin)

    launched += launch(first)
    while len(archive.x) < budget and time.time() - begin < hours * 3600:
        done = tester.poll()
        if done:
            x = np.array([np.frombuffer(tag, np.uint8) for tag, _, _ in done])
            f = np.array([(stiffness.pop(tag), t) for tag, t, _ in done])
            archive.add(x, f)
            P, F = np.concatenate([P, x]), np.concatenate([F, f])
            keep = best_first(F)[:population]
            P, F = P[keep], F[keep]
        free = min(tester.slots - len(tester.active) - len(tester.queue), budget - launched)
        if free > 0 and len(archive.x) >= len(first):
            launched += launch(offspring(P, F, free, seen, rng))
        if time.time() - saved > 600:
            save()
            saved = time.time()
            say(f"seed {seed}: {len(archive.x)} simulations, hypervolume {archive.growth()[-1] / 1e15:.4f}e15, {(time.time() - begin) / len(archive.x):.2f} s each")
    save()
    g = archive.growth() / 1e15
    say(f"seed {seed} finished: " + ", ".join(f"{n}: {g[n - 1]:.4f}" for n in (10, 100, 500, 1000, 2000, 5000, 10000, 20000) if n <= len(g)))


def save_tracks(tracks, path):
    out = {}
    for name, t in tracks.items():
        x, f = t.search.results
        out.update({f"{name} x": np.packbits(x, axis=1), f"{name} f": f, f"{name} curve": np.array(t.curve)})
        out[f"{name} cost"] = np.array([[float(k.width), k.rate, *v] for k, v in t.cost.items()])
        if hasattr(t.search, "t"):                                  # the planner also has cheap tests: keep all of them
            out.update({f"{name} tested x": np.packbits(t.search.x, axis=1), f"{name} tested e": t.search.e, f"{name} tested log t": t.search.t.astype(np.float32)})
    np.savez_compressed(path, **out)


def nmo_seeds(seeds, part, device, budget, hours):
    """MIT's NMO: networks trained on all full simulations so far propose the next ten designs."""
    from matengine.composites.gpu import ToughnessTester
    from matengine.composites.nmo import nmo
    check(ToughnessTester(M, device=device))
    begin, last = time.time(), [time.time()]
    lab = Lab(device)
    searches = {f"nmo {s}": Direct(nmo(start(s), budget, seed=s, device=f"cuda:{device}"), lambda p: youngs_modulus(p, M)) for s in seeds}

    def report(name, track):
        n = track.count(FULL)
        if n % 100 == 0:
            say(f"{name}: {n} simulations, hypervolume {track.curve[-1][3] / 1e15:.4f}e15, {(time.time() - begin) / 3600:.2f} h")
        if time.time() - last[0] > 600:
            last[0] = time.time()
            save_tracks({k: v for k, v in tracks.items() if v.curve}, OUT / f"nmo_{part}.npz")

    tracks = {}
    lab.race(searches, lambda n, t: tracks.setdefault(n, t) is None or t.count(FULL) >= budget or time.time() - begin > hours * 3600, report)
    save_tracks(tracks, OUT / f"nmo_{part}.npz")
    for name, t in tracks.items():
        g = np.array(t.curve)
        say(f"{name} finished: " + ", ".join(f"{int(r[0])}: {r[3] / 1e15:.4f}" for r in g[np.isin(g[:, 0], [10, 50, 100, 200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000]) | (np.arange(len(g)) == len(g) - 1)]))


def ours(seeds, part, device, budget, hours, alone=False):
    """The planner. With `alone`, one search after another has the GPU for itself, so that its elapsed time means something."""
    from matengine.composites.planner import MIDDLE, QUICK, Search
    begin, last, lab, gpu, tracks = time.time(), [time.time()], Lab(device), f"cuda:{device}", {}
    for test in (QUICK, MIDDLE, FULL):
        check(lab.tester(test), test)

    def save():
        save_tracks({k: v for k, v in tracks.items() if v.curve}, OUT / f"ours_{'alone_' * alone}{part}.npz")

    def report(name, track):
        row = track.curve[-1]
        say(f"{name}: {track.count(FULL)} full simulations, all work {track.spent():.1f}, hypervolume {row[3] / 1e15:.4f}e15, {row[4]:.0f} s, planning {row[5]:.0f} s")
        if time.time() - last[0] > 300:
            last[0] = time.time()
            save()

    for group in [[s] for s in seeds] if alone else [seeds]:
        searches = {f"ours {s}": Search(s, device=gpu) for s in group}
        lab.race(searches, lambda n, t: tracks.setdefault(n, t) is None or t.spent() >= budget or time.time() - begin > hours * 3600, report)
    save()


def saved():
    """(name, bits in the order they were tested, (stiffness, toughness), rows) of every saved run; rows: (full simulations, all work so far,
    seconds of planning) after every batch.

    The unit of work is the average full simulation of the NSGA-II runs. Work is counted in element-steps, so that long simulations of tough
    designs and all cheaper tests count for what they cost.
    """
    out, unit = [], np.mean([d["work"] / len(d["f"]) for d in map(np.load, sorted(OUT.glob("nsga2_*.npz")))])
    for file in sorted(OUT.glob("nsga2_*.npz")):
        d = np.load(file)
        n = np.arange(1.0, len(d["f"]) + 1)
        out.append((file.stem.replace("_", " "), d["x"], d["f"], np.c_[n, n, np.full(len(n), np.nan)]))
    for file in sorted([*OUT.glob("nmo_*.npz"), *OUT.glob("ours_*.npz")]):
        d = np.load(file)
        for name in [k[:-6] for k in d.files if k.endswith(" curve")]:
            c = d[name + " curve"]
            out.append((name, d[name + " x"], d[name + " f"], np.c_[c[:, 0], (c[:, 1] + c[:, 2]) / unit, c[:, 5] if c.shape[1] > 5 else np.full(len(c), np.nan)]))
    return [(name, np.unpackbits(x, axis=1)[:, :55], f, rows) for name, x, f, rows in out]


def runs():
    """{method: [(full simulations, all work, hypervolume in 1e15, seconds of planning) after every batch] of every run}"""
    out = {"nsga2": [], "nmo": [], "ours": []}
    for name, x, f, rows in saved():
        archive = Archive()
        archive.add(x, f)
        out[name.split()[0]].append(np.c_[rows[:, :2], archive.growth()[rows[:, 0].astype(int) - 1] / 1e15, rows[:, 2]])
    return out


def level(curve, work, column=2):
    """Value of a growth curve once this much work is done."""
    return np.r_[0.0, curve[:, column]][np.searchsorted(curve[:, 1], work, side="right")]


def reach(curves, target):
    """Work at which the mean of the curves reaches the target, or None if it does not while all runs last."""
    work = np.unique(np.concatenate([c[:, 1] for c in curves]))
    work = work[work <= min(c[-1, 1] for c in curves)]
    good = np.mean([level(c, work) for c in curves], 0) >= target - 1e-12
    return float(work[np.argmax(good)]) if good.any() else None


def summary():
    """Mean hypervolume of all runs of a method against the work done, and the work at which that mean reaches each target."""
    data = {k: v for k, v in runs().items() if v}
    ends = {k: min(c[-1, 1] for c in v) for k, v in data.items()}   # all runs of a method have at least this much work
    targets = {f"mean of {name} after the work of {ends[k]:.0f} simulations": float(np.mean([level(c, ends[k]) for c in data[k]]))
               for k, name in (("nsga2", "NSGA-II"), ("nmo", "NMO")) if k in data}
    out = {"targets, 1e15 N2/m4": {k: round(v, 3) for k, v in targets.items()}}
    for k, curves in data.items():
        row = out[k] = {"runs": len(curves), "work per run": round(ends[k], 1), "to reach the targets": {}}
        for name, target in targets.items():
            hit = reach(curves, target)
            alone = [next((r[1] for r in c if r[2] >= target), None) for c in curves]
            row["to reach the targets"][name] = None if hit is None else {
                "work": round(hit, 1), "full simulations": round(float(np.mean([level(c, hit, 0) for c in curves])), 1),
                "seconds of planning": round(float(np.mean([level(c, hit, 3) for c in curves]))) if np.isfinite(curves[0][-1, 3]) else None}
            row["to reach the targets"][name + ", each run"] = [None if a is None else round(float(a), 1) for a in alone]
        row["hypervolume at work (mean, standard deviation)"] = {
            n: [round(float(f([level(c, ends[k] if n == "end" else n) for c in curves])), 3) for f in (np.mean, np.std)]
            for n in (10, 20, 50, 100, 150, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000, "end") if n == "end" or n <= ends[k]}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def fronts():
    """{run: (bits, (stiffness, toughness), [(work, rows of the best trade-offs at that time)])}, at the end of each run and, for the planner
    of this package, after every batch of full tests."""
    out = {}
    for name, x, f, rows in saved():
        out[name] = x, f, [(work, np.flatnonzero(rank_and_crowding(f[:int(n)])[0] == 0)) for n, work, _ in (rows if name.startswith("ours") else rows[-1:])]
    return out


def reference(bits):
    return tensile_test(FULL.build(expand(bits)), FULL.material(M), every=FULL.every)[0]


def library():
    """Simulates the best designs of every run once more, with the reference simulator on the CPU, and saves the best of them all.

    A search picks designs whose simulation went well, so some of them owe their place to luck. The second value shows how much.
    """
    data, file, again = fronts(), OUT / "second.npz", {}
    if file.exists():
        with np.load(file) as d:
            again = {b.tobytes(): t for b, t in zip(np.unpackbits(d["x"], axis=1)[:, :55], d["toughness"])}
    new = {x[i].tobytes(): x[i] for x, _, steps in data.values() for _, best in steps for i in best}
    new = [b for k, b in new.items() if k not in again]
    with get_context("spawn").Pool() as pool:
        for n, (b, t) in enumerate(zip(new, pool.imap(reference, new)), 1):
            again[b.tobytes()] = t
            if n % 20 == 0 or n == len(new):
                say(f"{n} of {len(new)} designs simulated again")
                np.savez_compressed(file, x=np.packbits(np.array([np.frombuffer(k, np.uint8) for k in again]), axis=1), toughness=np.array(list(again.values())))
    bits, values, source, change, first, second = [], [], [], [], {}, {}
    for name, (x, f, steps) in data.items():
        t = np.array([again.get(b.tobytes(), np.nan) for b in x])
        for curves, v in ((first, f), (second, np.c_[f[:, 0], t])):
            curves.setdefault(name.split()[0], []).append(np.array([[len(best), work, hypervolume(v[best]) / 1e15] for work, best in steps]))
        best = steps[-1][1]
        change.append(np.log(t[best] / f[best, 1]))
        bits.append(x[best])
        values.append(np.c_[f[best, 0], np.minimum(f[best, 1], t[best])])       # the library quotes the lower of the two values
        source += [name.split()[0]] * len(best)
    bits, values, source, change = np.concatenate(bits), np.concatenate(values), np.array(source), np.concatenate(change)
    out = {"designs simulated twice": len(change), "median size of the change of toughness": round(float(np.median(np.abs(change))), 4),
           "share that changes by more than 10 %": round(float(np.mean(np.abs(change) > 0.1)), 3), "hypervolume of the best designs, first and second simulation": {}}
    for k in first:
        out["hypervolume of the best designs, first and second simulation"][k] = {
            n: [round(float(np.mean([level(c, min(n, c[-1, 1])) for c in curves[k]])), 3) for curves in (first, second)]
            for n in ((50, 100, 150, 200, 300) if k == "ours" else (max(int(np.ceil(c[-1, 1])) for c in first[k]),))}
    if "ours" in second:
        out["work of the planner to reach the others' end, first and second simulation"] = {
            k: [None if w is None else round(w, 1) for w in (reach(curves["ours"], np.mean([c[-1, 2] for c in curves[k]])) for curves in (first, second))]
            for k in first if k != "ours"}
    (OUT / "second.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    keep = np.unique(bits, axis=0, return_index=True)[1]
    bits, values, source = bits[keep], values[keep], source[keep]
    front = np.flatnonzero(rank_and_crowding(values)[0] == 0)
    front = front[np.argsort(-values[front, 0])]
    np.savez_compressed(OUT.parents[1] / "models" / "composites.npz", x=np.packbits(bits[front], axis=1), stiffness=values[front, 0], toughness=values[front, 1],
                        source=source[front])
    say(f"library of {len(front)} designs, hypervolume {hypervolume(values) / 1e15:.3f}e15:", {str(k): int(v) for k, v in zip(*np.unique(source[front], return_counts=True))})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["nsga2", "nmo", "ours", "summary", "library"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--budget", type=int, default=None, help="simulations per seed (default 20000 for nsga2, 5000 for nmo; for ours 280, cheap tests included)")
    ap.add_argument("--hours", type=float, default=8.0, help="stop and save after this time")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--processes", type=int, default=None, help="share the seeds of nmo or ours among this many processes (default: one per GPU)")
    ap.add_argument("--alone", action="store_true", help="for ours: one search at a time on each GPU, to measure elapsed time")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.task in ("summary", "library"):
        return {"summary": summary, "library": library}[a.task]()
    context = get_context("spawn")
    if a.task == "nsga2":
        jobs = [context.Process(target=nsga2, args=(s, i % a.gpus, a.budget or 20000, a.hours)) for i, s in enumerate(a.seeds)]
    else:
        task, budget = (nmo_seeds, 5000) if a.task == "nmo" else (ours, 280)
        n = min(a.processes or a.gpus, len(a.seeds))
        more = {"alone": a.alone} if a.task == "ours" else {}
        jobs = [context.Process(target=task, args=(a.seeds[i::n], i, i % a.gpus, a.budget or budget, a.hours), kwargs=more) for i in range(n)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    sys.exit(any(j.exitcode for j in jobs))


if __name__ == "__main__":
    main()
