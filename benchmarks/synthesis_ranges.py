"""Recipe answers that are right in 99 of 100 cases: sure answers on ingredients, and ranges for the numbers.

    python benchmarks/synthesis_ranges.py fit FOLDER     # set thresholds on five sets of held-out materials (trains five models into FOLDER, 5 minutes)
    python benchmarks/synthesis_ranges.py test           # one test on DiffSyn's test materials with the model that never saw them

Every material counts the same, however many recipes it has. Intervals come from drawing whole materials again and again.

The sealed test ran once with commit 4be77e6 (results/synthesis/ranges_test_sealed.json): sure answers 98.4 % right, 99 % ranges held 98.6 %.
Looking at the wrong answers showed rows whose composition was never recorded: no Si, Al, P, Ge or B at all. Since then such rows are left
out, as evidence and as truth, and the template, which is part of the question, is no longer asked for. Numbers with this rule are therefore
from a test that had been seen.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from synthesis import folds, truth  # noqa: E402

from matengine.synthesis import TEST, RecipeModel, Recipes, Structures  # noqa: E402
from matengine.synthesis import ranges as A  # noqa: E402

OUT = ROOT / "results" / "synthesis"
TARGETS, THRESHOLDS = (90, 99), np.round(np.arange(.9, 1, .0025), 4)


def train(job):
    k, path = job
    torch.set_num_threads(1)
    if not path.exists():
        r, s = Recipes.load(), Structures.load()
        RecipeModel(r, s).fit(list(folds(r))[k][0]).save(path)


def ask(model, rows):
    """For every material: predicted distribution, its true recipes, and the share of them that hold each ingredient."""
    r = model.recipes
    true = truth(r, model.structures, rows[A.recorded(r.raw[rows])])
    found = [A.informed(p, r.raw) for p in model.predict_pairs(np.array(list(true)), tilt=0)]
    return [(p, r.raw[i], A.ingredients(r.raw[i]).mean(0), A.shares(p, r.raw)) for p, i in zip(found, true.values())]


def draws(n, times=2000):
    return np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), times)


def between(top, bottom, w):
    """95 % interval of sum(top) / sum(bottom) over drawn materials."""
    return np.quantile((w @ top) / np.maximum(w @ bottom, 1e-9), [.025, .975]).round(4).tolist()


def ingredient_answers(asked, threshold):
    y, p = np.stack([a[2] for a in asked]), np.stack([a[3] for a in asked])
    right, sure = np.where(p > .5, y, 1 - y), 2 * np.abs(p - .5) >= threshold
    out = {"questions": int(sure.size), "answered at all, right": round(float(right.mean()), 4), "sure": round(float(sure.mean()), 4),
           "sure and right": round(float(right[sure].mean()), 4), "interval": between((right * sure).sum(1), sure.sum(1), draws(len(asked)))}
    return out | {"each": {n: [round(float(sure[:, j].mean()), 3), round(float(right[sure[:, j], j].mean()), 4) if sure[:, j].any() else None] for j, n in enumerate(A.INGREDIENTS)}}


def range_answers(asked, recipes, levels):
    """How often do the ranges hold the published value, and how much of the literature do they span?"""
    out, w = {}, draws(len(asked))
    for target, level in levels.items():
        held, wide = np.zeros((len(asked), 12)), np.zeros((len(asked), 12))
        for i, (p, true, _, _) in enumerate(asked):
            ends = np.array([A.interval(p, recipes.raw, j, level[n]) for j, n in enumerate(recipes.names)])
            eps = 1e-6 * np.abs(true) + 1e-9
            held[i] = ((true >= ends[:, 0] - eps) & (true <= ends[:, 1] + eps)).mean(0)
            q = recipes.to_quantile(ends.T)
            wide[i] = q[1] - q[0]
        one = np.ones(len(asked))
        out[target] = {"held": round(float(held.mean()), 4), "interval": between(held.mean(1), one, w), "literature spanned": round(float(wide.mean()), 3),
                       "each": {n: [round(float(held[:, j].mean()), 4), round(float(wide[:, j].mean()), 3)] for j, n in enumerate(recipes.names)}}
    return out


def fit(folder):
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"cv{k}.npz" for k in range(5)]
    with ProcessPoolExecutor(min(4, os.cpu_count())) as pool:
        list(pool.map(train, enumerate(paths)))
    r, s, asked = Recipes.load(), Structures.load(), []
    for path, (_, held) in zip(paths, folds(r)):
        asked += ask(RecipeModel.load(path, r, s), held)
    weight = np.concatenate([np.full(len(a[1]), 1 / len(a[1])) for a in asked])
    needed = np.concatenate([np.stack([A.level(a[0], r.raw, j, a[1][:, j]) for j in range(12)], 1) for a in asked])
    levels = {t: {} for t in TARGETS}
    for j, n in enumerate(r.names):
        order = np.argsort(needed[:, j])
        c = np.cumsum(weight[order]) / weight.sum()
        for t in TARGETS:
            levels[t][n] = round(float(np.ceil(needed[order[np.searchsorted(c, t / 100)], j] * 1e4)) / 1e4, 4)
    # the lowest threshold whose sure answers are right in 99 % even at the lower end of the interval
    sure = next(float(t) for t in THRESHOLDS if ingredient_answers(asked, t)["interval"][0] >= .99)
    A.SETTINGS.write_text(json.dumps({"sure": sure, "levels": levels}, indent=1) + "\n")
    return {"materials": len(asked), "recipes": len(needed), "threshold": sure, "ingredients": ingredient_answers(asked, sure), "ranges": range_answers(asked, r, levels)}


def test():
    r, s = Recipes.load(), Structures.load()
    asked, settings = ask(RecipeModel.load(ROOT / "models" / "recipes_trainval.npz", r, s), np.flatnonzero(r.split == TEST)), json.loads(A.SETTINGS.read_text())
    return {"materials": len(asked), "recipes": sum(len(a[1]) for a in asked), "ingredients": ingredient_answers(asked, settings["sure"]), "ranges": range_answers(asked, r, settings["levels"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fit", "test"])
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT / "build" / "folds")
    a = ap.parse_args()
    torch.set_num_threads(min(4, os.cpu_count()))
    result = fit(a.folder) if a.mode == "fit" else test()
    (OUT / f"ranges_{a.mode}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
