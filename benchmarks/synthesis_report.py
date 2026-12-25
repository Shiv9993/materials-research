"""Paired comparison of two scored files from benchmarks/synthesis.py, overall and on harder subsets of the test split.

    python benchmarks/synthesis_report.py                    # writes results/synthesis/summary.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from matengine.synthesis import TEST, TRAIN, VAL, Recipes, Structures  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "synthesis"


def subsets(recipes, structures, keys):
    """Boolean masks over the scored materials, in the order of `keys`."""
    fit, held = np.flatnonzero(recipes.split == TRAIN), np.flatnonzero(recipes.split == TEST)
    zeolites, osdas, papers = set(recipes.zeolite[fit]), set(recipes.osda[fit]), set(recipes.doi[recipes.split <= VAL])
    name = lambda r: f"{structures.zeolites[recipes.zeolite[r]]}|{structures.osdas[recipes.osda[r]]}"
    rows = {}
    for r in held:
        rows.setdefault(name(r), []).append(r)
    first = np.array([rows[k][0] for k in keys])
    new_z = ~np.isin(recipes.zeolite[first], list(zeolites))
    new_o = ~np.isin(recipes.osda[first], list(osdas))
    clean = np.array([not papers & set(recipes.doi[rows[k]]) for k in keys])
    return {"all test materials": np.ones(len(keys), bool), "zeolite and OSDA both known": ~new_z & ~new_o,
            "OSDA never seen in training": new_o, "zeolite never seen in training": new_z,
            "every recipe from a paper not used in training or validation": clean}


def compare(a, b, mask, draws=10000, seed=0):
    """Means of a (ours) and b (theirs) with a paired bootstrap interval for the relative change, over materials."""
    pick = np.random.default_rng(seed).integers(0, mask.sum(), (draws, mask.sum()))
    f = lambda p, r: 2 * p * r / (p + r)
    out = {"materials": int(mask.sum())}
    for c in ["wsd", "crps", "f1"] + [c for c in a if c.startswith("err ")]:
        if c == "f1":
            x, y = [d[["precision", "recall"]].to_numpy()[mask] for d in (a, b)]
            m = lambda v: f(*v.mean(0))
            bx, by = [f(v[pick].mean(1)[:, 0], v[pick].mean(1)[:, 1]) for v in (x, y)]
        else:
            x, y = a[c].to_numpy()[mask], b[c].to_numpy()[mask]
            m = np.nanmean
            bx, by = np.nanmean(x[pick], 1), np.nanmean(y[pick], 1)
            if np.isnan(m(x)):
                continue
        change = 100 * (bx / np.where(by > 0, by, np.nan) - 1)
        low, high = np.nanpercentile(change, [2.5, 97.5])
        out[c] = dict(ours=round(float(m(x)), 4), theirs=round(float(m(y)), 4), change_percent=round(100 * float(m(x) / m(y) - 1), 1),
                      interval_95=[round(float(low), 1), round(float(high), 1)])
    return out


def main():
    recipes, structures = Recipes.load(), Structures.load()
    ours, more, theirs = (pd.read_csv(OUT / f"{n}.csv") for n in ("test_ours", "test_trainval_ours", "test_diffsyn"))
    assert (ours.key == theirs.key).all() and (ours.key == more.key).all()
    masks = subsets(recipes, structures, list(ours.key))
    report = {"same training data as DiffSyn": {k: compare(ours, theirs, m) for k, m in masks.items() if m.sum() > 1},
              "ours also trained on the validation split": {"all test materials": compare(more, theirs, masks["all test materials"])}}
    (OUT / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    for title, block in report.items():
        print(f"\n{title}")
        for k, r in block.items():
            print(f"  {k} ({r['materials']})")
            for c, v in r.items():
                if c != "materials" and (k == "all test materials" or not c.startswith("err")):
                    print(f"    {c:15s} ours {v['ours']:9.4f}  DiffSyn {v['theirs']:9.4f}  {v['change_percent']:+6.1f} %  [{v['interval_95'][0]:+.1f}, {v['interval_95'][1]:+.1f}]")


if __name__ == "__main__":
    main()
