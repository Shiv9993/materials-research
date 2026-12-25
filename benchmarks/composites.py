"""Stiff and tough composites: how many full fracture simulations does a search need? Everything runs on the same simulator (needs a GPU).

    python benchmarks/composites.py nsga2 --seeds 0 1        # MIT's modified NSGA-II, 20,000 simulations; sets the target
"""
import argparse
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
from matengine.composites.simulator import Material  # noqa: E402
from matengine.composites.stiffness import youngs_modulus  # noqa: E402

M = Material()
OUT = Path(os.environ.get("MATENGINE_RESULTS", Path(__file__).resolve().parents[1] / "results" / "composites"))
# toughness in MPa of twelve random designs from the reference simulator (matengine/composites/simulator.py), for the start-up check
CHECK = np.array([.592, .872, 1.067, 1.554, 1.040, 1.405, 1.073, .843, .384, .670, .502, .792])


def say(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def check(tester):
    """The GPU must agree with the reference simulator before any result counts."""
    x = random_designs(12, np.random.default_rng(0))
    x = x[np.argsort(expand(x).mean((1, 2)))]
    error = np.abs(np.log(tester.run(expand(x)) / 1e6 / CHECK))
    say(f"check against the reference simulator: median deviation {np.median(error):.2%}, largest {error.max():.2%}")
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
        x = next(self.generator)
        while True:
            yield FULL, x
            f = np.c_[self.stiffness(expand(x)), self.toughness]
            self.archive.add(x, f)
            try:
                x = self.generator.send(f)
            except StopIteration:
                return

    def tell(self, toughness):
        self.toughness = toughness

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
            self.testers[test] = ToughnessTester(test.material(M), slots=int(np.clip(128 * 32000 / area, 128, 512)), every=max(10, int(4000 / test.rate) // 10 * 10),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["nsga2"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--hours", type=float, default=8.0, help="stop and save after this time")
    ap.add_argument("--gpus", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    context = get_context("spawn")
    jobs = [context.Process(target=nsga2, args=(s, i % a.gpus, a.budget, a.hours)) for i, s in enumerate(a.seeds)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    sys.exit(any(j.exitcode for j in jobs))


if __name__ == "__main__":
    main()
