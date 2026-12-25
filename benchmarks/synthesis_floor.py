"""How good can any recipe model get on DiffSyn's distance? The published recipes themselves disagree, and that sets a floor.

    python benchmarks/synthesis_floor.py --diffsyn <repo>

For test materials with at least four recipes this compares
* two random halves of the material's own published recipes, a prediction no model can be expected to beat, and
* recipes from one paper against recipes that other papers report for the very same material,
with DiffSyn's released predictions and with ours, scored against the same recipes.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from matengine.synthesis import TEST, RecipeModel, Recipes, Structures, metrics as M  # noqa: E402


def measure(job):
    own, doi, models, scale, seed = job
    rng, out, distance = np.random.default_rng(seed), {}, lambda a, b: M.wasserstein(a, b, scale)
    halves = {k: [] for k in ("other half of its own recipes", *models)}
    for _ in range(4):
        i = rng.permutation(len(own))[:300]
        a, b = own[i[:len(i) // 2]], own[i[len(i) // 2:]]
        halves["other half of its own recipes"].append(distance(a, b))
        for k, x in models.items():
            halves[k].append(distance(x, b))
    out["halves"] = {k: float(np.mean(v)) for k, v in halves.items()}
    papers = list(dict.fromkeys(doi))
    if len(papers) > 1:
        rest = {k: [] for k in ("other papers on the same material", *models)}
        for d in papers[:6]:
            b = own[doi == d][:400]
            rest["other papers on the same material"].append(distance(own[doi != d][:400], b))
            for k, x in models.items():
                rest[k].append(distance(x, b))
        out["papers"] = {k: float(np.mean(v)) for k, v in rest.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diffsyn", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    recipes, structures = Recipes.load(), Structures.load()
    model = RecipeModel.load(ROOT / "models" / "recipes_train.npz", recipes, structures)
    theirs = pd.read_csv(a.diffsyn / "runs/diff/system/run1/syn_pred_agg-cond_scale_0.75-test.csv")
    groups = theirs.groupby(["zeo", "osda"]).indices
    values = theirs[recipes.names].to_numpy()
    rows = np.flatnonzero((recipes.split == TEST) & ~structures.is_dense[recipes.zeolite])
    pairs, which = recipes.systems(rows)
    jobs, rng = [], np.random.default_rng(0)
    for n, (pair, prediction) in enumerate(zip(pairs, model.predict_pairs(pairs))):
        own = rows[which == n]
        if len(own) < 4:
            continue
        g = groups[structures.zeolites[pair[0]], structures.osdas[pair[1]]]
        models = {"DiffSyn": values[rng.choice(g, min(400, len(g)), replace=False)], "ours": recipes.raw[prediction.sample(400, seed=n)]}
        jobs.append((recipes.raw[own], recipes.doi[own], models, recipes.scale, n))
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(measure, sorted(jobs, key=lambda j: -len(j[0]))))
    table = {}
    for kind in ("halves", "papers"):
        t = pd.DataFrame([r[kind] for r in results if kind in r])
        table[kind] = {"materials": len(t), **{k: round(float(v), 4) for k, v in t.mean().items()}}
    (ROOT / "results" / "synthesis" / "floor.json").write_text(json.dumps(table, indent=1) + "\n")
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
