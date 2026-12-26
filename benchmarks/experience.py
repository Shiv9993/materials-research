"""Builds the memory of the planner, models/experience.npz, from searches on practice materials. Runs on CPU cores.

    python benchmarks/experience.py search --materials 1 2 3 4       # the planner from scratch, about 1.5 hours per material and core
    python benchmarks/experience.py table                            # tests the best designs of all materials on each of them, writes the memory
    python benchmarks/experience.py practice --materials 1 2 3 4 5   # goes on with the best designs of all; new materials start from the memory
    python benchmarks/experience.py table                            # and so on: every round makes the memory better

The memory in this package: materials 1 to 20 from scratch, then two rounds of practice with 25 to 40 added (13 to 16 joined in the second).
Materials 21 to 24 and 41 to 44 were for checks during development and never entered it. Numbers from 101 upwards belong to the comparison in
`new_materials.py`, and so does the calibrated material: nothing the planner learned about them is in the memory.

`results/composites/practice/` holds all 300,000 tests of these searches. From them, `table` builds the memory of this package again, in about an
hour on 4 cores. To teach it a material of your own number, run `search` or `practice` for that number first and `table` afterwards. The planner
was still being improved between the rounds, so repeating the searches gives a similar memory, not the same one. What all this cost is in
`results/composites/practice.json`.
"""
import argparse
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")                                # one search per core
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matengine.composites.designs import K  # noqa: E402
from matengine.composites.evolution import best_first, hypervolume  # noqa: E402
from matengine.composites.experience import FILE, Experience, Recall  # noqa: E402
from matengine.composites.materials import random_material  # noqa: E402
from matengine.composites.planner import FULL, MIDDLE, QUICK, UNIT, Model, Search, simulate  # noqa: E402

FOLDER = Path(os.environ.get("MATENGINE_RESULTS", Path(__file__).resolve().parents[1] / "results" / "composites")) / "practice"
PER_MATERIAL = 60, 20                                               # designs to remember, and how many of them get middle tests everywhere


def load(number):
    """Every test done so far on a practice material: bits, stiffness, log toughness in the three tests (NaN if not done)."""
    with np.load(FOLDER / f"{number}.npz") as f:
        return np.unpackbits(f["x"], axis=1)[:, :K], f["e"].astype(float), f["t"].astype(float)


def save(number, x, e, t):
    """Adds tests to those done before."""
    if (FOLDER / f"{number}.npz").exists():
        x, e, t = (np.concatenate(p) for p in zip(load(number), (x, e, t)))
    first, same = np.unique(np.packbits(x, axis=1), axis=0, return_index=True, return_inverse=True)[1:]
    every = np.full((len(first), 3), np.nan)
    for row, k in zip(t, same.ravel()):
        every[k] = np.where(np.isnan(every[k]), row, every[k])
    np.savez_compressed(FOLDER / f"{number}.npz", x=np.packbits(x[first], axis=1), e=e[first].astype(np.float32), t=every.astype(np.float32))


def value(t):
    """Expected log toughness in the full test from the best test each design had, with the mean ratios between the tests."""
    first, second = np.nanmean(t[:, 1] - t[:, 0]), np.nanmean(t[:, 2] - t[:, 1])
    quick, middle, full = t.T
    return np.where(np.isnan(full), np.where(np.isnan(middle), quick + first + second - 0.1, middle + second - 0.05), full)


def drive(search, number, stop):
    """Runs a search on this core until stop(search) is true after a full test, and stores its tests."""
    begin, work = time.time(), 0.0
    for test, designs in search:
        out = np.array([simulate((test, b, search.material)) for b in designs])
        search.tell(out[:, 0])
        work += out[:, 1].sum()
        if test == FULL and stop(search):
            break
    save(number, search.x, search.e, search.t)
    print(time.strftime("[%H:%M:%S]"), f"material {number}: hypervolume {hypervolume(search.results[1]) / 1e15:.3f}e15 after {len(search.order)} full tests, "
          f"{len(search.x)} designs, {work / UNIT:.0f} units of work, {(time.time() - begin) / 60:.0f} min", flush=True)


def scratch(job):
    """The planner without memory."""
    number, full_tests = job
    drive(Search(number, material=random_material(number)), number, lambda s: len(s.order) >= full_tests)


def practice(job):
    """Goes on with an earlier search, after 60 middle and 6 full tests of what is known, or starts one with the memory. Then `rounds` times 400
    quick, 20 middle and 2 full tests."""
    number, rounds, seed = job
    material, start = random_material(number), 0
    if (FOLDER / f"{number}.npz").exists():
        x, e, t = load(number)
        s = Search(seed, material=material, warmup=0)
        s._start = lambda: iter(())
        s.x, s.e, s.t, start = x, e, t, len(x)
        s.seen, s.order = {b.tobytes() for b in x}, list(np.flatnonzero(~np.isnan(t[:, 2])))
        for level in (1, 2):
            r = ~np.isnan(t[:, level])
            s.ratio[level] = Model.of_ratio(seed=seed + level).fit(x[r], s._numbers(x[r], e[r], t[r, level - 1]), t[r, level] - t[r, level - 1])
        s.ahead = [(~np.isnan(t[:, k])).sum() + 3 * n - n * start // s.counts[0] for k, n in enumerate(s.counts)]
    else:
        s = Recall(seed, Experience.load(), recall=(50, 50), counts=(400, 20, 2), material=material)
        s.ahead = [0, 20, 0]
    drive(s, number, lambda s: len(s.x) >= start + 400 * rounds)


def toughness(job):
    return simulate(job)[0]


def table(pool):
    """Quick tests of the best designs, and middle tests of the most promising ones, on every material; then writes the memory."""
    numbers = sorted(int(f.stem) for f in FOLDER.glob("*.npz"))
    data = {m: load(m) for m in numbers}
    ranked = {m: [x[i] for i in best_first(np.c_[e, np.exp(value(t))])[:200]] for m, (x, e, t) in data.items()}
    designs, source = {}, []
    for rank in range(PER_MATERIAL[0]):                             # a design belongs to the material where it ranks best
        for k, m in enumerate(numbers):
            if rank < len(ranked[m]) and ranked[m][rank].tobytes() not in designs:
                designs[ranked[m][rank].tobytes()] = len(designs)
                source.append(k)
    some = np.unique([[i for i in (designs.get(b.tobytes()) for b in ranked[m]) if i is not None][:PER_MATERIAL[1]] for m in numbers])
    every = np.array([np.frombuffer(b, np.uint8) for b in designs])
    out = {}
    for level, test, rows in ((0, QUICK, np.arange(len(every))), (1, MIDDLE, some)):
        known = {(m, b.tobytes()): v for m, (x, _, t) in data.items() for b, v in zip(x, t[:, level]) if not np.isnan(v)}
        missing = [(m, i) for m in numbers for i in rows if (m, every[i].tobytes()) not in known]
        print(f"{len(rows)} designs on {len(numbers)} materials in the {'quick' if level == 0 else 'middle'} test, {len(missing)} still to do", flush=True)
        done = pool.map(toughness, [(test, every[i], random_material(m)) for m, i in missing], chunksize=20)
        known |= {(m, every[i].tobytes()): np.log(v) for (m, i), v in zip(missing, done)}
        out[level] = np.array([[known[m, every[i].tobytes()] for m in numbers] for i in rows], np.float32)
    pairs = []                                                      # every middle test with its full test
    for k, (x, e, t) in enumerate(data.values()):
        r = np.flatnonzero(~np.isnan(t[:, 1] + t[:, 2]))
        pairs.append((np.packbits(x[r], axis=1), e[r].astype(np.float32), t[r, 1].astype(np.float32), t[r, 2].astype(np.float32), np.full(len(r), k, np.int16)))
    np.savez_compressed(FILE, designs=np.packbits(every, axis=1), source=np.array(source, np.int16), materials=np.array(numbers, np.int16), quick=out[0],
                        rows=some.astype(np.int32), middle=out[1],
                        **{f"pairs {n}": np.concatenate(p) for n, p in zip(("x", "e", "before", "after", "material"), zip(*pairs))})
    print(f"wrote {FILE}: {len(every)} designs", flush=True)
    for k, m in enumerate(numbers):                                 # the next round of practice goes on from these designs too
        from matengine.composites.designs import expand
        from matengine.composites.stiffness import youngs_modulus
        t = np.full((len(every), 3), np.nan)
        t[:, 0], t[some, 1] = out[0][:, k], out[1][:, k]
        save(m, every, youngs_modulus(expand(every), random_material(m)), t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["search", "table", "practice"])
    ap.add_argument("--materials", type=int, nargs="+", default=[*range(1, 21), *range(25, 41)])
    ap.add_argument("--full-tests", type=int, default=36, help="for search")
    ap.add_argument("--rounds", type=int, default=3, help="for practice")
    ap.add_argument("--seed", type=int, default=1000, help="for practice; the number of the material is added")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    with get_context("fork").Pool(a.workers) as pool:
        if a.task == "search":
            pool.map(scratch, [(m, a.full_tests) for m in a.materials], chunksize=1)
        elif a.task == "practice":
            pool.map(practice, [(m, a.rounds, a.seed + m) for m in a.materials], chunksize=1)
        else:
            table(pool)


if __name__ == "__main__":
    main()
