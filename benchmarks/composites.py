"""Stiff and tough composites: how many full fracture simulations does a search need? Everything runs on the same simulator (needs a GPU).

    python benchmarks/composites.py nsga2 --seeds 0 1 2 3                               # MIT's modified NSGA-II, 20,000 simulations each
    python benchmarks/composites.py nmo --seeds 0 1 2 3                                 # MIT's network-guided search (NMO)
    python benchmarks/composites.py ours --seeds 0 1 2 3 4 5 6 7 8 9 --processes 4      # this package, for the work of 300 full simulations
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
from matengine.composites.planner import FULL  # noqa: E402
from matengine.composites.simulator import Material, tensile_test  # noqa: E402
from matengine.composites.stiffness import fast_modulus, youngs_modulus  # noqa: E402

M = Material()
UNIT = 1.4727e9                                                     # element-steps of an average full simulation in the two NSGA-II runs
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
    say(f"check of {test} against the reference simulator: median deviation {np.median(error):.2%}, largest {error.max():.2%}, {(error < .01).sum()} of 12 within 1 %")
    if np.median(error) > 0.02 or test == FULL and error.max() > 0.2:       # a rounding difference can send a crack another way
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


def ours(seeds, part, device, budget, hours):
    from matengine.composites.planner import MIDDLE, QUICK, Search
    begin, last, lab = time.time(), [time.time()], Lab(device)
    searches = {f"ours {s}": Search(s, stiffness=lambda p: youngs_modulus(p, M, device=f"cuda:{device}"), estimate=fast_modulus) for s in seeds}
    for test in (QUICK, MIDDLE, FULL):
        check(lab.tester(test), test)

    def report(name, track):
        say(f"{name}: {track.count(FULL)} full simulations, all work {track.spent():.1f}, hypervolume {track.curve[-1][3] / 1e15:.4f}e15, {(time.time() - begin) / 60:.0f} min")
        if time.time() - last[0] > 300:
            last[0] = time.time()
            save_tracks({k: v for k, v in tracks.items() if v.curve}, OUT / f"ours_{part}.npz")

    tracks = {}
    lab.race(searches, lambda n, t: tracks.setdefault(n, t) is None or t.spent() >= budget or time.time() - begin > hours * 3600, report)
    save_tracks(tracks, OUT / f"ours_{part}.npz")


def runs():
    """{method: [(full simulations, all simulation work, hypervolume in 1e15, seconds of planning) after every batch]} of every saved run.

    The unit of work is the average full simulation of the NSGA-II runs. Work is counted in element-steps, so that long simulations of tough
    designs and all cheaper tests count for what they cost.
    """
    out, work = {"nsga2": [], "nmo": [], "ours": []}, []
    for f in sorted(OUT.glob("nsga2_*.npz")):
        d = np.load(f)
        a = Archive()
        a.add(np.unpackbits(d["x"], axis=1)[:, :55], d["f"])
        n = np.arange(1, len(a.x) + 1)
        out["nsga2"].append(np.c_[n, n, a.growth() / 1e15, np.full(len(n), np.nan)])
        work.append(d["work"] / len(n))
    unit = float(np.mean(work))
    for f in sorted([*OUT.glob("nmo_*.npz"), *OUT.glob("ours_*.npz")]):
        d = np.load(f)
        for k in d.files:
            if k.endswith(" curve"):
                c = d[k]
                out[k.split()[0]].append(np.c_[c[:, 0], (c[:, 1] + c[:, 2]) / unit, c[:, 3] / 1e15, c[:, 5] if c.shape[1] > 5 else np.full(len(c), np.nan)])
    return out


def summary():
    """Mean hypervolume of all runs of a method against the work done, and the work at which that mean reaches each target."""
    data = {k: v for k, v in runs().items() if v}
    level = lambda c, work, column=2: np.r_[0.0, c[:, column]][np.searchsorted(c[:, 1], work, side="right")]
    ends = {k: min(c[-1, 1] for c in v) for k, v in data.items()}   # all runs of a method have at least this much work
    targets = {f"mean of {name} after the work of {ends[k]:.0f} simulations": float(np.mean([level(c, ends[k]) for c in data[k]]))
               for k, name in (("nsga2", "NSGA-II"), ("nmo", "NMO")) if k in data}
    out = {"targets, 1e15 N2/m4": {k: round(v, 3) for k, v in targets.items()}}
    for k, curves in data.items():
        work = np.unique(np.concatenate([c[:, 1] for c in curves]))
        work = work[work <= ends[k]]
        mean = np.mean([level(c, work) for c in curves], 0)
        row = out[k] = {"runs": len(curves), "work per run": round(ends[k], 1), "to reach the targets": {}}
        for name, target in targets.items():
            hit = work[np.argmax(mean >= target - 1e-12)] if mean.max() >= target - 1e-12 else None
            alone = [next((r[1] for r in c if r[2] >= target), None) for c in curves]
            row["to reach the targets"][name] = None if hit is None else {
                "work": round(float(hit), 1), "full simulations": round(float(np.mean([level(c, hit, 0) for c in curves])), 1),
                "seconds of planning": round(float(np.mean([level(c, hit, 3) for c in curves]))) if np.isfinite(curves[0][-1, 3]) else None}
            row["to reach the targets"][name + ", each run"] = [None if a is None else round(float(a), 1) for a in alone]
        row["hypervolume at work (mean, standard deviation)"] = {
            n: [round(float(f([level(c, n) for c in curves])), 3) for f in (np.mean, np.std)]
            for n in (10, 20, 50, 100, 150, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000) if n <= ends[k]}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def fronts():
    """{run: (bits, (stiffness, toughness))} of the best trade-offs that each saved run ends with."""
    out = {}
    for name in sorted(OUT.glob("*_*.npz")):
        if name.name.startswith(("nsga2_", "nmo_", "ours_")):
            d = np.load(name)
            pairs = [(name.stem.replace("_", " "), "x", "f")] if "x" in d.files else [(k[:-2], k, k[:-1] + "f") for k in d.files if k.endswith(" x") and "tested" not in k]
            for run, x, f in pairs:
                best = np.flatnonzero(rank_and_crowding(d[f])[0] == 0)
                out[run] = np.unpackbits(d[x][best], axis=1)[:, :55], d[f][best]
    return out


def reference(bits):
    return tensile_test(FULL.build(expand(bits)), FULL.material(M), every=FULL.every)[0]


def library():
    """Simulates the best designs of every run once more, with the reference simulator on the CPU, and saves the best of them all.

    A search picks designs whose simulation went well, so some of them owe their place to luck. The second value shows how much.
    """
    runs, file = fronts(), OUT / "second.npz"
    again = {}
    if file.exists():
        with np.load(file) as d:
            again = {b.tobytes(): t for b, t in zip(np.unpackbits(d["x"], axis=1)[:, :55], d["toughness"])}
    new = [b for b in {b.tobytes(): b for x, _ in runs.values() for b in x}.values() if b.tobytes() not in again]
    with get_context("spawn").Pool() as pool:
        for n, (b, t) in enumerate(zip(new, pool.imap(reference, new)), 1):
            again[b.tobytes()] = t
            if n % 20 == 0 or n == len(new):
                say(f"{n} of {len(new)} designs simulated again")
                np.savez_compressed(file, x=np.packbits(np.array([np.frombuffer(k, np.uint8) for k in again]), axis=1), toughness=np.array(list(again.values())))
    x, f, source, change, table = [], [], [], [], {}
    for run, (bits, first) in runs.items():
        second = np.c_[first[:, 0], [again[b.tobytes()] for b in bits]]
        table.setdefault(run.split()[0], []).append([hypervolume(first) / 1e15, hypervolume(second) / 1e15])
        change.append(np.log(second[:, 1] / first[:, 1]))
        x.append(bits)
        f.append(np.minimum(first, second))                         # the library quotes the lower of the two values
        source += [run.split()[0]] * len(bits)
    x, f, source, change = np.concatenate(x), np.concatenate(f), np.array(source), np.concatenate(change)
    out = {"change of toughness in the second simulation, median": round(float(np.median(np.abs(change))), 4),
           "share of designs that change by more than 10 %": round(float(np.mean(np.abs(change) > 0.1)), 3),
           "hypervolume, first and second simulation": {k: {"mean": np.mean(v, 0).round(3).tolist(), "each run": np.round(v, 3).tolist()} for k, v in table.items()}}
    (OUT / "second.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    keep = np.unique(x, axis=0, return_index=True)[1]
    x, f, source = x[keep], f[keep], source[keep]
    front = np.flatnonzero(rank_and_crowding(f)[0] == 0)
    front = front[np.argsort(-f[front, 0])]
    np.savez_compressed(OUT.parents[1] / "models" / "composites.npz", x=np.packbits(x[front], axis=1), stiffness=f[front, 0], toughness=f[front, 1], source=source[front])
    say(f"library of {len(front)} designs, hypervolume {hypervolume(f) / 1e15:.3f}e15:", {str(k): int(v) for k, v in zip(*np.unique(source[front], return_counts=True))})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["nsga2", "nmo", "ours", "summary", "library"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--budget", type=int, default=None, help="simulations per seed (default 20000 for nsga2, 5000 for nmo; for ours 300, cheap tests included)")
    ap.add_argument("--hours", type=float, default=8.0, help="stop and save after this time")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--processes", type=int, default=None, help="share the seeds of nmo or ours among this many processes (default: one per GPU)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.task in ("summary", "library"):
        return {"summary": summary, "library": library}[a.task]()
    context = get_context("spawn")
    if a.task == "nsga2":
        jobs = [context.Process(target=nsga2, args=(s, i % a.gpus, a.budget or 20000, a.hours)) for i, s in enumerate(a.seeds)]
    else:
        task, budget = (nmo_seeds, 5000) if a.task == "nmo" else (ours, 300)
        n = min(a.processes or a.gpus, len(a.seeds))
        jobs = [context.Process(target=task, args=(a.seeds[i::n], i, i % a.gpus, a.budget or budget, a.hours)) for i in range(n)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    sys.exit(any(j.exitcode for j in jobs))


if __name__ == "__main__":
    main()
