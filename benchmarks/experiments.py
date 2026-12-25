"""How many real experiments does it take to find the best materials? The benchmark of Liang et al. (npj Comput. Mater. 2021).

    python benchmarks/experiments.py p3ht --workers 4        # one dataset
    python benchmarks/experiments.py summary                 # table from the saved runs
    python benchmarks/experiments.py check --workers 4       # our copy of MIT's planner against the one run they published

Pool-based: each planner starts from the same two random experiments and may only pick rows that were really measured. The score is the
number of experiments until 80 % of the top 5 % materials are found. The MIT baselines are re-implemented: a Gaussian process with one
length scale per variable (their best) and a random forest, both with the acquisition -mean + 2 sd. The authors published one run, made
with a single length scale; `check` repeats that variant and `tests/test_lab.py` compares the two.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.linalg import cho_factor, cho_solve, solve_triangular  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from matengine.lab.experiments import ROOT5, ExperimentPlanner  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "lab"
MAXIMISE = {"crossed_barrel", "p3ht", "autoam"}
CYCLES = {"agnp": 90, "autoam": 60, "crossed_barrel": 250, "p3ht": 130, "perovskite": 60}
DEVELOPMENT = ("p3ht", "agnp")                                      # used to choose the exploration weight of our planner
SEEDS = [4295, 8508, 326, 3135, 1549, 2528, 1274, 6545, 5971, 6269, 2422, 4287, 9320, 4932, 951, 4304, 1745, 5956, 7620, 4545, 6003,
         9885, 5548, 9477, 30, 8992, 7559, 5034, 9071, 6437, 3389, 9816, 8617, 3712, 3626, 1660, 3309, 2427, 9872, 938, 5156, 7409,
         7672, 3411, 3559, 9966, 7331, 8273, 8484, 5127]            # the authors' first fifty


def load(name):
    """Candidates, value to minimise (repeat measurements averaged as in the authors' code) and the indices of the top 5 %."""
    t = pd.read_csv(ROOT / "data" / "experiments" / f"{name}.csv")
    x, y = list(t.columns[:-1]), t.columns[-1]
    if name in MAXIMISE:
        t[y] = -t[y]
    g = t.groupby(x)[y].agg(lambda v: v.unique().mean()).reset_index()
    values = g[y].to_numpy(float)
    return g[x].to_numpy(float), values, set(np.argsort(values, kind="stable")[:math.ceil(len(values) * 0.05)].tolist())


def _loss(t, x, y, ard):
    """Negative log marginal likelihood of a GP with Matern-5/2 plus bias kernel, and its gradient in the log parameters."""
    d, n = x.shape[1], len(y)
    scale = np.exp(t[:d] if ard else np.repeat(t[0], d))
    v, bias, noise = np.exp(t[-3:])
    d2 = (x[:, None] - x[None]) ** 2 / scale ** 2
    r = np.sqrt(d2.sum(-1))
    e = np.exp(-ROOT5 * r)
    k0 = v * (1 + ROOT5 * r + 5 / 3 * r * r) * e
    try:
        c = cho_factor(k0 + bias + (noise + 1e-8) * np.eye(n), lower=True)
    except np.linalg.LinAlgError:
        return 1e10, np.zeros_like(t)
    a = cho_solve(c, y)
    w = np.outer(a, a) - cho_solve(c, np.eye(n))
    g = -0.5 * np.einsum("ij,ijk->k", w * (5 / 3 * v * (1 + ROOT5 * r) * e), d2)
    return (0.5 * y @ a + np.log(np.diag(c[0])).sum() + 0.5 * n * np.log(2 * np.pi),
            np.r_[g if ard else g.sum(), -0.5 * (w * k0).sum(), -0.5 * bias * w.sum(), -0.5 * noise * np.trace(w)])


class GaussianProcess:
    """The benchmark's GP: maximum likelihood with restarts, inputs and outputs standardised on the measured data."""

    def __init__(self, x, ard=True, ratio=2.0, restarts=3):
        self.x, self.ard, self.ratio, self.restarts = x, ard, ratio, restarts
        self.rng, self.last, self.seen, self.y = np.random.default_rng(0), None, [], []

    def tell(self, i, y):
        self.seen.append(i)
        self.y.append(y)

    def ask(self):
        x, seen, y = self.x, self.seen, np.array(self.y)
        mu, sd = x[seen].mean(0), x[seen].std(0)
        z = (x - mu) / np.where(sd > 0, sd, 1)
        t = (y - y.mean()) / (y.std() or 1)
        d = x.shape[1] if self.ard else 1
        starts = [np.r_[np.zeros(d), 0, 0, np.log(0.01)]] + ([self.last] if self.last is not None else [])
        while len(starts) < self.restarts + 1:
            starts.append(self.rng.normal(0, 1, d + 3))
        box = [(-5, 6)] * d + [(-6, 6), (-8, 6), (-10, 4)]
        best = min((minimize(_loss, s, args=(z[seen], t, self.ard), jac=True, method="L-BFGS-B", bounds=box, options={"maxiter": 100})
                    for s in starts), key=lambda r: r.fun)
        self.last = best.x
        scale, (v, bias, noise) = np.exp(best.x[:d]), np.exp(best.x[d:])

        def kernel(a, b):
            r = np.sqrt((((a[:, None] - b[None]) / scale) ** 2).sum(-1))
            return v * (1 + ROOT5 * r + 5 / 3 * r * r) * np.exp(-ROOT5 * r) + bias
        rest = np.setdiff1d(np.arange(len(x)), seen)
        c = cho_factor(kernel(z[seen], z[seen]) + (noise + 1e-8) * np.eye(len(seen)), lower=True)
        ks = kernel(z[rest], z[seen])
        s2 = v + bias + noise - (solve_triangular(c[0], ks.T, lower=True) ** 2).sum(0)
        score = -ks @ cho_solve(c, t) + self.ratio * np.sqrt(np.maximum(s2, 1e-12))
        return int(rest[len(rest) - 1 - np.argmax(score[::-1])])    # ties go to the last candidate, as in the original


class RandomForest(GaussianProcess):
    def ask(self):
        from sklearn.ensemble import RandomForestRegressor
        x, seen, y = self.x, self.seen, np.array(self.y)
        rest = np.setdiff1d(np.arange(len(x)), seen)
        forest = RandomForestRegressor(100, random_state=len(seen), n_jobs=1).fit(x[seen], (y - y.mean()) / (y.std() or 1))
        trees = np.stack([e.predict(x[rest]) for e in forest.estimators_])
        score = -trees.mean(0) + self.ratio * trees.std(0)
        return int(rest[len(rest) - 1 - np.argmax(score[::-1])])


PLANNERS = {"ours": ExperimentPlanner, "MIT GP": GaussianProcess, "MIT RF": RandomForest,
            "MIT GP, our exploration weight": lambda x: GaussianProcess(x, ratio=1.0),
            "MIT GP, one length scale": lambda x: GaussianProcess(x, ard=False)}


def run(name, planner, seed, cycles):
    """Fraction of the top 5 % found after each experiment."""
    x, y, top = load(name)
    random.seed(seed)
    chosen = random.sample(list(range(len(y))), 2)
    p = PLANNERS[planner](x)
    for i in chosen:
        p.tell(i, y[i])
    while len(chosen) < min(cycles, len(y)):
        i = p.ask()
        p.tell(i, y[i])
        chosen.append(i)
    return np.cumsum([i in top for i in chosen]) / len(top)


def needed(curves, level=0.8):
    """Experiments until `level` of the top materials are found; runs that never get there count as one more than was tried."""
    return np.where(curves[:, -1] >= level, (curves >= level).argmax(1) + 1, curves.shape[1] + 1)


def summary():
    out = {}
    for name in CYCLES:
        f = OUT / f"{name}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        n = {k: needed(d[k]) for k in d.files if not k.startswith("seconds")}
        size, _, top = load(name)
        row = {"candidates": len(size), "top": len(top), "role": "development" if name in DEVELOPMENT else "test"}
        for k, v in n.items():
            row[k] = {"mean": round(float(v.mean()), 1), "median": float(np.median(v)), "not reached": int((v > d[k].shape[1]).sum())}
            if k != "ours":
                m = min(len(v), len(n["ours"]))
                pick = np.random.default_rng(0).integers(0, m, (10000, m))
                change = 100 * (n["ours"][:m][pick].mean(1) / v[:m][pick].mean(1) - 1)
                row[k]["ours vs this, %"] = [round(100 * float(n["ours"][:m].mean() / v[:m].mean() - 1), 1)] + [round(float(q), 1) for q in np.percentile(change, [2.5, 97.5])]
        out[name] = row
    (OUT / "experiments.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, row in out.items():
        print(f"\n{name}: {row['candidates']} candidates, {row['top']} top, {row['role']}")
        for k, v in row.items():
            if isinstance(v, dict):
                extra = f"  ours vs this {v['ours vs this, %'][0]:+.1f} % [{v['ours vs this, %'][1]:+.1f}, {v['ours vs this, %'][2]:+.1f}]" if k != "ours" else ""
                print(f"  {k:32s} mean {v['mean']:6.1f}  median {v['median']:5.0f}  not reached {v['not reached']}{extra}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=[*CYCLES, "summary", "check"])
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.dataset == "summary":
        return summary()
    if a.dataset == "check":
        with ProcessPoolExecutor(a.workers) as pool:
            jobs = [pool.submit(run, "crossed_barrel", "MIT GP, one length scale", s, 160) for s in SEEDS]
            found = np.stack([j.result() for j in jobs])
        return np.savez_compressed(OUT / "mit_gp_check.npz", found=np.rint(found * 30).astype(np.uint8))
    curves = {}
    for k in list(PLANNERS)[:4]:
        start = time.time()
        with ProcessPoolExecutor(a.workers) as pool:
            jobs = [pool.submit(run, a.dataset, k, s, CYCLES[a.dataset]) for s in SEEDS[:a.repeats]]
            curves[k] = np.stack([j.result() for j in jobs])
        curves[f"seconds {k}"] = time.time() - start
        print(f"{a.dataset} {k}: mean {needed(curves[k]).mean():.1f} experiments, {time.time() - start:.0f} s", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"{a.dataset}.npz", **curves)


if __name__ == "__main__":
    main()
