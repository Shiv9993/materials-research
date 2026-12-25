"""Recipe prediction against DiffSyn, scored with DiffSyn's own metrics.

    python benchmarks/synthesis.py cv --fold 0              # system-disjoint cross-validation, test split never touched
    python benchmarks/synthesis.py dev  --diffsyn <repo>    # validation systems DiffSyn did not train on
    python benchmarks/synthesis.py test --diffsyn <repo>    # the held-out test split

<repo> is a clone of github.com/eltonpan/zeosyn_gen: its released predictions are re-scored with the same code as ours.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from matengine.synthesis import TEST, TRAIN, VAL, RecipeModel, Recipes, Structures  # noqa: E402
from matengine.synthesis import metrics as M  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "synthesis"
PER_RECIPE = 50                                                     # DiffSyn draws 50 predictions per test recipe
RUN = {"dev": "runs/diff/system/v3/syn_pred_agg-cond_scale_0.75-val.csv",
       "test": "runs/diff/system/run1/syn_pred_agg-cond_scale_0.75-test.csv"}

_state = {}


def _score(job):
    key, predicted, true = job
    r = _state["recipes"]
    precision, recall = M.coverage(predicted, true)
    cap = _state["cap"]
    q = np.random.default_rng(0).permutation(len(predicted))[:1000]
    return dict(key=key, n=len(true), wsd=M.wasserstein(predicted[:cap], true[:cap], r.scale), precision=precision, recall=recall,
                crps=M.crps(r.to_quantile(predicted[q]), r.to_quantile(true)),
                contradictions=M.contradictions(predicted, r.names, r.scale),
                **{f"err {n}": e for n, e in zip(r.names, M.mean_errors(predicted, true))})


def score(jobs, recipes, cap=None, workers=None):
    """Score (key, predicted recipes, true recipes) jobs in parallel -> one row per material."""
    _state.update(recipes=recipes, cap=cap)
    jobs = sorted(jobs, key=lambda j: -len(j[1]))                   # big systems first keeps the workers busy
    torch.set_num_threads(1)
    with ProcessPoolExecutor(workers or min(3, os.cpu_count())) as pool:
        return pd.DataFrame(pool.map(_score, jobs)).sort_values("key", ignore_index=True)


def truth(recipes, structures, rows):
    """{(zeolite, OSDA): recipe rows} for the scored materials; failed (dense/amorphous) syntheses are not scored."""
    pairs, owner = recipes.systems(rows)
    return {tuple(p): rows[owner == i] for i, p in enumerate(pairs) if not structures.is_dense[p[0]]}


def summary(df):
    p, r = df.precision.mean(), df.recall.mean()
    out = dict(n=len(df), wsd=df.wsd.mean(), precision=p, recall=r, f1=2 * p * r / (p + r), crps=df.crps.mean(),
               contradictions=df.contradictions.mean())
    return pd.Series({**out, **{c: df[c].mean() for c in df if c.startswith("err ")}})


def our_predictions(model, true, per=PER_RECIPE, tilt=None, seed=0):
    kw = {} if tilt is None else {"tilt": tilt}
    keys = list(true)
    predictions = model.predict_pairs(np.array(keys), **kw)
    return {k: model.recipes.raw[p.sample(per * len(true[k]), seed=seed + i)] for i, (k, p) in enumerate(zip(keys, predictions))}


def diffsyn_predictions(path, recipes, structures, true):
    t = pd.read_csv(path)
    z = {c: i for i, c in enumerate(structures.zeolites)}
    o = {c: i for i, c in enumerate(structures.osdas)}
    x = t[recipes.names].to_numpy(np.float32)
    group = t.groupby([t.zeo.map(z), t.osda.map(o)]).indices
    return {k: x[group[k]] for k in true}


def jobs(predicted, true, recipes, structures):
    return [(f"{structures.zeolites[k[0]]}|{structures.osdas[k[1]]}", predicted[k], recipes.raw[true[k]]) for k in true]


def folds(recipes, k=5, seed=0):
    """Cross-validation in which every (zeolite, OSDA) system is held out exactly once."""
    from sklearn.model_selection import KFold
    rows = np.flatnonzero(recipes.split != TEST)
    pairs, owner = recipes.systems(rows)
    for _, held in KFold(k, shuffle=True, random_state=seed).split(pairs):
        m = np.isin(owner, held)
        yield rows[~m], rows[m]


def new_validation_rows(recipes):
    """Validation recipes of systems that do not occur in the training split."""
    train, val = np.flatnonzero(recipes.split == TRAIN), np.flatnonzero(recipes.split == VAL)
    seen = {tuple(p) for p in recipes.systems(train)[0]}
    pairs, owner = recipes.systems(val)
    return train, val[np.array([tuple(p) not in seen for p in pairs])[owner]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["cv", "dev", "test"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--diffsyn", help="clone of github.com/eltonpan/zeosyn_gen")
    ap.add_argument("--with-validation", action="store_true", help="test mode: also learn from the validation split")
    a = ap.parse_args()
    recipes, structures = Recipes.load(), Structures.load()
    if a.mode == "cv":
        fit_rows, rows = list(folds(recipes))[a.fold]
    elif a.mode == "dev":
        fit_rows, rows = new_validation_rows(recipes)
    else:
        fit_rows = np.flatnonzero(recipes.split <= VAL if a.with_validation else recipes.split == TRAIN)
        rows = np.flatnonzero(recipes.split == TEST)
    true = truth(recipes, structures, rows)
    torch.set_num_threads(a.threads)
    model = RecipeModel(recipes, structures).fit(fit_rows, seeds=range(a.seeds), verbose=True)
    start = time.time()
    predicted = our_predictions(model, true)
    drawn = sum(map(len, predicted.values()))
    print(f"trained in {model.seconds:.0f} s; {drawn} recipes for {len(true)} materials in {time.time() - start:.1f} s", flush=True)

    tag = {"cv": f"cv{a.fold}", "dev": "dev", "test": "test_trainval" if a.with_validation else "test"}[a.mode]
    OUT.mkdir(parents=True, exist_ok=True)
    ours = score(jobs(predicted, true, recipes, structures), recipes, cap=300 if a.mode == "cv" else None)
    ours.to_csv(OUT / f"{tag}_ours.csv", index=False, float_format="%.6g")
    table = {"ours": summary(ours)}
    if a.mode != "cv" and a.diffsyn:
        theirs = diffsyn_predictions(Path(a.diffsyn) / RUN[a.mode], recipes, structures, true)
        theirs = score(jobs(theirs, true, recipes, structures), recipes)
        theirs.to_csv(OUT / f"{a.mode}_diffsyn.csv", index=False, float_format="%.6g")
        table["DiffSyn"] = summary(theirs)
    if a.mode == "test":
        model.save(Path(__file__).resolve().parents[1] / "models" / f"recipes_{'trainval' if a.with_validation else 'train'}.npz")
    print(pd.DataFrame(table).round(4).to_string())


if __name__ == "__main__":
    main()
