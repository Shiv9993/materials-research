"""Contact placement and probe routing for the self-driving semiconductor lab of Siemenn et al. (arXiv:2411.09892).

    python benchmarks/lab.py route      # 115 arrays of 7x5 films with three contacts each: our path, the paper's planner, the optimum
    python benchmarks/lab.py contacts   # validity of our contact poses, also when the film outline is detected imperfectly

The authors' images and network weights could not be downloaded, so film arrays are synthetic, in the paper's layout. The scatter of
contacts is set so that the paper's two planners reproduce their published median path lengths (381.7 mm noisy, about 402 mm plain).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from matengine.lab import contacts, exact, route  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "lab"
PIXEL_MM, PROBE_MM = 0.081, 4.5
NOISE = (0.02, 0.05, 0.1, 0.2, 0.3)                                 # the paper does not give its noise level, so the best of these is used


def array(rng, pitch=9.0, spread=1.05):
    """Contact midpoints (mm) on a 7x5 array of films, three per film."""
    c = np.stack(np.meshgrid(np.arange(7) * pitch, np.arange(5) * pitch), -1).reshape(-1, 2)
    return (c[:, None] + rng.normal(0, 0.25, (35, 1, 2)) + rng.normal(0, spread, (35, 3, 2))).reshape(-1, 2)


def film(rng, radius_mm=3.6, n=200):
    """Outline of one drop-cast film: a slightly elliptical disc with smooth boundary noise. Returns radius(angle) and centre."""
    centre, wobble = (n - 1) / 2 + rng.normal(0, 3, 2), rng.normal(0, 0.05, 7)
    size, a, turn, phase = radius_mm * rng.uniform(0.88, 1.12), rng.uniform(0.85, 1.15), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi, 7)

    def radius(t):
        r = size / np.sqrt((np.cos(t - turn) / a) ** 2 + (a * np.sin(t - turn)) ** 2)
        for k in range(2, 7):
            r = r * (1 + wobble[k] / k ** 0.5 * np.cos(k * t + phase[k]))
        return r
    return radius, centre


def mask(radius, centre, offset=lambda t: 0, n=200):
    y, x = np.mgrid[:n, :n]
    t = np.arctan2(y - centre[0], x - centre[1])
    return np.hypot(y - centre[0], x - centre[1]) * PIXEL_MM <= radius(t) + offset(t)


def christofides(D):
    import networkx as nx
    from networkx.algorithms.approximation import christofides as tour
    c = tour(nx.from_numpy_array(D))[:-1]
    k = c.index(0)
    c = c[k:] + c[:k]
    return min(route.path_length(D, np.array(c)), route.path_length(D, np.array([0] + c[:0:-1])))


def _route(seed):
    D = route.distances(array(np.random.default_rng(1000 + seed)))
    timed = lambda f: (lambda s: (f(), time.perf_counter() - s))(time.perf_counter())
    (_, ours), t_ours = timed(lambda: route.plan(D))
    row = {"ours": ours, "seconds ours": t_ours, "greedy": route.greedy(D)[1], "christofides": christofides(D)}
    for a in NOISE:
        (_, row[f"noisy {a}"]), row["seconds noisy"] = timed(lambda: route.noisy_greedy(D, noise=a, seed=seed))
    row["optimum"], row["seconds proof"] = timed(lambda: exact.optimum(D, ours))
    return row


def routes(n=115):
    route.plan(route.distances(array(np.random.default_rng(0))))    # compile before timing
    route.noisy_greedy(np.eye(4), generations=1)
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        rows = list(pool.map(_route, range(n)))
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    best = min(NOISE, key=lambda a: d[f"noisy {a}"].mean())
    excess = lambda k: 100 * (d[k] / d["optimum"] - 1)
    out = {"arrays": n, "contacts per array": 105, "paper's planner, best noise level": best}
    for k, label in [("ours", "ours"), (f"noisy {best}", "paper's planner (noisy Dijkstra), tuned"), ("noisy 0.02", "paper's planner, noise 0.02"),
                     ("greedy", "Dijkstra"), ("christofides", "Christofides")]:
        e = excess(k)
        out[label] = {"median length mm": round(float(np.median(d[k])), 2), "mean excess over optimum %": round(float(e.mean()), 4),
                      "worst excess %": round(float(e.max()), 3), "optimal": int((e < 1e-6).sum())}
    waste, theirs = d["ours"] - d["optimum"], d[f"noisy {best}"] - d["optimum"]
    pick = np.random.default_rng(0).integers(0, n, (10000, n))
    cut = 100 * (1 - waste[pick].sum(1) / theirs[pick].sum(1))
    out["wasted travel removed %"] = {"value": round(100 * float(1 - waste.sum() / theirs.sum()), 2), "interval_95": [round(float(q), 2) for q in np.percentile(cut, [2.5, 97.5])]}
    out["path shorter than the paper's planner by %"] = round(100 * float(1 - d["ours"].sum() / d[f"noisy {best}"].sum()), 2)
    out["optimum, median length mm"] = round(float(np.median(d["optimum"])), 2)
    out["milliseconds per plan"] = {"ours": round(1e3 * float(np.median(d["seconds ours"])), 1), "paper's planner, same machine": round(1e3 * float(np.median(d["seconds noisy"])), 1)}
    return out


def _contacts(job):
    seed, error = job
    rng = np.random.default_rng([7, seed])
    radius, centre = film(rng)
    true = mask(radius, centre)
    c, p = rng.normal(0, 1, 8) / np.arange(1, 9) ** 0.5, rng.uniform(0, 2 * np.pi, 8)
    unit = np.sqrt((1 / np.arange(1, 9)).sum() / 2)
    seen = mask(radius, centre, lambda t: error * sum(c[k] * np.cos(k * t + p[k]) for k in range(8)) / unit) if error else true
    start = time.perf_counter()
    poses, clearance = contacts.contact_poses(seen, PIXEL_MM)
    took = time.perf_counter() - start
    overlap = (seen & true).sum() / (seen | true).sum()
    return len(poses), sum(contacts.is_valid(true, q, PROBE_MM / PIXEL_MM) for q in poses), clearance.min() if len(poses) else 0, overlap, took


def placement(films=1000):
    contacts.contact_poses(mask(*film(np.random.default_rng(0))), PIXEL_MM)
    out = {}
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        for error in (0.0, 0.1, 0.2, 0.3, 0.4):
            r = np.array(list(pool.map(_contacts, [(s, error) for s in range(films)], chunksize=20)), float)
            out[f"outline error {error} mm"] = {"films": films, "contacts": int(r[:, 0].sum()), "valid %": round(100 * float(r[:, 1].sum() / r[:, 0].sum()), 2),
                                                "outline overlap (IoU)": round(float(r[:, 3].mean()), 3), "milliseconds per film": round(1e3 * float(np.median(r[:, 4])), 1)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["route", "contacts"])
    a = ap.parse_args()
    result = routes() if a.part == "route" else placement()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.part}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
