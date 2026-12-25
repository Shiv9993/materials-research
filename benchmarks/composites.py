"""Stiff and tough composites: how many full fracture simulations does a search need? Everything runs on the same simulator (needs a GPU).

    python benchmarks/composites.py nsga2 --seeds 0 1        # MIT's modified NSGA-II, 20,000 simulations; sets the target
    python benchmarks/composites.py nmo --seeds 0 1 2 3      # MIT's network-guided search (NMO)
    python benchmarks/composites.py ours --seeds 0 1 2 3 4   # the planner of this package, until 300 full simulations
    python benchmarks/composites.py summary                  # simulations each search needs to reach the target
    python benchmarks/composites.py library                  # best designs of all runs -> models/composites.npz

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
from matengine.composites.evolution import Archive, best_first, hypervolume, offspring  # noqa: E402
from matengine.composites.planner import FULL  # noqa: E402
from matengine.composites.simulator import Material, tensile_test  # noqa: E402
from matengine.composites.stiffness import youngs_modulus  # noqa: E402

M = Material()
OUT = Path(os.environ.get("MATENGINE_RESULTS", Path(__file__).resolve().parents[1] / "results" / "composites"))
# toughness in MPa of twelve random designs from the reference simulator (matengine/composites/simulator.py), for the start-up check
CHECK = np.array([.592, .872, 1.067, 1.554, 1.040, 1.405, 1.073, .843, .384, .670, .502, .792])


def say(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def check(tester, test=FULL):
    """The GPU must agree with the reference simulator before any result counts."""
    x = random_designs(12, np.random.default_rng(0))
    x = x[np.argsort(expand(x).mean((1, 2)))]
    reference = CHECK if test == FULL else np.array([tensile_test(test.build(p), test.material(M), every=test.every)[0] / 1e6 for p in expand(x)])
    error = np.abs(np.log(tester.run(expand(x)) / 1e6 / reference))
    say(f"check of {test} against the reference simulator: median deviation {np.median(error):.2%}, largest {error.max():.2%}")
    if np.median(error) > 0.02 or error.max() > 0.2:
        raise SystemExit("the GPU simulator disagrees with the reference")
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
        self.search, self.steps, self.curve, self.cost, self.begin = search, iter(search), [], {}, time.time()

    def count(self, test):
        return self.cost.get(test, [0, 0])[0]

    def row(self):
        """(full tests, element-steps in full tests, element-steps in cheaper tests, hypervolume, seconds)"""
        x, f = self.search.results
        return [len(x), self.cost.get(FULL, [0, 0])[1], sum(c[1] for t, c in self.cost.items() if t != FULL), hypervolume(f), time.time() - self.begin]


class Lab:
    """GPU testers shared by searches that run side by side, so that small batches still fill the GPU."""

    def __init__(self, device=0):
        self.device, self.testers = device, {}

    def tester(self, test):
        if test not in self.testers:
            from matengine.composites.gpu import ToughnessTester
            area = np.prod(test.build(np.ones((20, 20), np.uint8)).shape)
            self.testers[test] = ToughnessTester(test.material(M), slots=int(np.clip(128 * 32000 / area, 128, 512)), every=test.every,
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
                test, x = next(track.steps)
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
                tracks[name].search.tell(toughness)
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
        if hasattr(t.search, "t"):                                  # the planner also has cheaper tests: keep all of them
            out.update({f"{name} tested x": np.packbits(t.search.x, axis=1), f"{name} tested e": t.search.e, f"{name} tested log t": t.search.t})
    np.savez_compressed(path, **out)


def nmo_seeds(seeds, device, budget, hours):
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
            save_tracks({k: v for k, v in tracks.items() if v.curve}, OUT / f"nmo_gpu{device}.npz")

    tracks = {}
    lab.race(searches, lambda n, t: tracks.setdefault(n, t) is None or t.count(FULL) >= budget or time.time() - begin > hours * 3600, report)
    save_tracks(tracks, OUT / f"nmo_gpu{device}.npz")
    for name, t in tracks.items():
        g = np.array(t.curve)
        say(f"{name} finished: " + ", ".join(f"{int(r[0])}: {r[3] / 1e15:.4f}" for r in g[np.isin(g[:, 0], [10, 50, 100, 200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000]) | (np.arange(len(g)) == len(g) - 1)]))


def ours(seeds, device, budget, hours):
    from matengine.composites.planner import Search
    begin, last, lab = time.time(), [time.time()], Lab(device)
    searches = {f"ours {s}": Search(s, stiffness=lambda p: youngs_modulus(p, M, device=f"cuda:{device}")) for s in seeds}
    for test in next(iter(searches.values())).tests:
        check(lab.tester(test), test)

    def report(name, track):
        n = track.count(FULL)
        if n <= 50 or n % 50 == 0:
            r = track.curve[-1]
            say(f"{name}: {n} full simulations, cheaper ones worth {r[2] / (r[1] / n):.1f}, hypervolume {r[3] / 1e15:.4f}e15, {(time.time() - begin) / 60:.0f} min")
        if time.time() - last[0] > 300:
            last[0] = time.time()
            save_tracks({k: v for k, v in tracks.items() if v.curve}, OUT / f"ours_gpu{device}.npz")

    tracks = {}
    lab.race(searches, lambda n, t: tracks.setdefault(n, t) is None or t.count(FULL) >= budget or time.time() - begin > hours * 3600, report)
    save_tracks(tracks, OUT / f"ours_gpu{device}.npz")


def runs():
    """{method: [(simulations, cost of cheaper tests in full simulations, hypervolume in 1e15)]} of every saved run."""
    out, work = {"nsga2": [], "nmo": [], "ours": []}, []
    for f in sorted(OUT.glob("nsga2_*.npz")):
        d = np.load(f)
        a = Archive()
        a.add(np.unpackbits(d["x"], axis=1)[:, :55], d["f"])
        g = a.growth() / 1e15
        out["nsga2"].append(np.c_[np.arange(1, len(g) + 1), np.zeros(len(g)), g])
        work.append(d["work"] / len(g))
    unit = float(np.mean(work))                                     # element-steps of an average full simulation of the baseline
    for f in sorted([*OUT.glob("nmo_gpu*.npz"), *OUT.glob("ours_gpu*.npz")]):
        d = np.load(f)
        for k in d.files:
            if k.endswith(" curve"):
                c = d[k]
                out[k.split()[0]].append(np.c_[c[:, 0], c[:, 2] / unit, c[:, 3] / 1e15])
    return out


def summary():
    data = runs()
    target = float(np.mean([c[-1, 2] for c in data["nsga2"]]))
    table = {"target hypervolume, 1e15 N2/m4": round(target, 4), "target": "mean of NSGA-II after " + ", ".join(str(int(c[-1, 0])) for c in data["nsga2"]) + " simulations"}
    for name, curves in data.items():
        rows = []
        for c in curves:
            hit = np.flatnonzero(c[:, 2] >= target)
            rows.append([c[hit[0], 0], c[hit[0], 0] + c[hit[0], 1]] if len(hit) else [np.nan, np.nan])
        rows = np.array(rows)
        at = lambda n: [round(float(c[c[:, 0] <= n][-1, 2]), 4) for c in curves if c[-1, 0] >= n]
        table[name] = {"runs": len(curves), "reached the target": int(np.isfinite(rows[:, 0]).sum()) if len(rows) else 0,
                       "full simulations to target": [None if np.isnan(v) else int(v) for v in rows[:, 0]] if len(rows) else [],
                       "including cheaper tests": [None if np.isnan(v) else round(float(v), 1) for v in rows[:, 1]] if len(rows) else [],
                       "hypervolume": {n: at(n) for n in (10, 20, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000) if at(n)}}
    (OUT / "summary.json").write_text(json.dumps(table, indent=1) + "\n")
    print(json.dumps(table, indent=1))


def library():
    """The Pareto front of every design that had a full simulation in any run."""
    x, f, source = [], [], []
    for name in sorted(OUT.glob("*_*.npz")):
        d = np.load(name)
        pairs = [("nsga2", d["x"], d["f"])] if "x" in d.files else [(k.split()[0], d[k], d[k[:-1] + "f"]) for k in d.files if k.endswith(" x") and "tested" not in k]
        for who, bits, values in pairs:
            x.append(np.unpackbits(bits, axis=1)[:, :55])
            f.append(values)
            source += [who] * len(values)
    x, f, source = np.concatenate(x), np.concatenate(f), np.array(source)
    order = np.lexsort((-f[:, 1], -f[:, 0]))
    front = order[f[order, 1] > np.maximum.accumulate(np.r_[-np.inf, f[order[:-1], 1]])]
    np.savez_compressed(OUT.parents[1] / "models" / "composites.npz", x=np.packbits(x[front], axis=1), stiffness=f[front, 0], toughness=f[front, 1], source=source[front])
    print(len(f), "designs simulated,", len(front), "on the front:", dict(zip(*np.unique(source[front], return_counts=True))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["nsga2", "nmo", "ours", "summary", "library"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--budget", type=int, default=None, help="full simulations per seed (default 20000 for nsga2, 5000 for nmo, 300 for ours)")
    ap.add_argument("--hours", type=float, default=8.0, help="stop and save after this time")
    ap.add_argument("--gpus", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.task in ("summary", "library"):
        return {"summary": summary, "library": library}[a.task]()
    context = get_context("spawn")
    if a.task == "nsga2":
        jobs = [context.Process(target=nsga2, args=(s, i % a.gpus, a.budget or 20000, a.hours)) for i, s in enumerate(a.seeds)]
    else:
        task, budget = (nmo_seeds, 5000) if a.task == "nmo" else (ours, 300)
        jobs = [context.Process(target=task, args=(a.seeds[i::a.gpus], i, a.budget or budget, a.hours)) for i in range(min(a.gpus, len(a.seeds)))]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    sys.exit(any(j.exitcode for j in jobs))


if __name__ == "__main__":
    main()
