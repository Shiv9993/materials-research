"""Answers about a recipe with a tested hit rate: which ingredients the gel holds, and a range for every number.

One exact recipe can never be right in 99 of 100 cases, because the published recipes for one and the same material differ. Two other kinds
of answers can: "surely in" or "surely not in" for the ingredients the model is sure of, and ranges made just wide enough. Both were set on
materials held back from training and then tested once on others (benchmarks/synthesis_ranges.py).
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

SETTINGS = Path(__file__).resolve().parents[2] / "models" / "recipe_ranges.json"
INGREDIENTS = ("Si", "Al", "P", "Ge", "B", "Na", "K", "OH", "F")


def ingredients(raw):
    """Which ingredients does each recipe hold? (N, 12) numbers -> (N, 9) yes or no. The data set codes 'none' as a large ratio."""
    si_al, al_p, si_ge, si_b, na, k, oh, f = np.asarray(raw, float).T[:8]
    si = (si_al > 0) | (si_ge > 0) | (si_b > 0)
    al = np.where(si, si_al < 390, al_p > 0)
    return np.stack([si, al, (al_p > 0) & (al_p < 1.6), si & (si_ge < 90), si & (si_b < 240), na > 0, k > 0, oh > 0, f > 0], 1)


def recorded(raw):
    """Is the gel's composition known at all? A zeolite needs Si, Al, P, Ge or B; 803 rows of the data set hold none of them."""
    return ingredients(raw)[:, :5].any(1)


def informed(prediction, raw):
    """The part of a prediction that rests on recipes with a recorded composition (all of it if there is none)."""
    k = recorded(raw[prediction.rows])
    return replace(prediction, rows=prediction.rows[k], p=prediction.p[k] / prediction.p[k].sum()) if prediction.p[k].sum() > 0 else prediction


def shares(prediction, raw):
    """Predicted share of recipes that hold each ingredient. Use a prediction made with tilt=0."""
    return prediction.p @ ingredients(raw[prediction.rows]) / prediction.p.sum()


def level(prediction, raw, j, y):
    """Smallest central share of the predicted distribution of number j whose range holds each value y; infinite if no range does."""
    v, eps = raw[prediction.rows, j], 1e-6 * np.abs(y) + 1e-9
    order = np.argsort(v, kind="stable")
    c = np.r_[0, np.cumsum(prediction.p[order])]
    c /= c[-1]
    below, upto = c[np.searchsorted(v[order], y - eps)], c[np.searchsorted(v[order], y + eps, side="right")]
    return np.where((upto <= 0) | (below >= 1 - 1e-12), np.inf, np.maximum(np.maximum(1 - 2 * upto, 2 * below - 1), 0))


def interval(prediction, raw, j, share):
    """The central range of number j that holds this share of the predicted distribution."""
    v = raw[prediction.rows, j]
    order = np.argsort(v, kind="stable")
    c = np.cumsum(prediction.p[order])
    at = np.searchsorted(c / c[-1], [(1 - share) / 2 + 1e-12, (1 + share) / 2 - 1e-12])
    return v[order[np.minimum(at, len(v) - 1)]]


def answers(prediction, recipes, settings=SETTINGS):
    """Ingredients that are surely in, surely not in or open (with their share), and the ranges {90 or 99: (12, 2) numbers}."""
    s, prediction = json.loads(Path(settings).read_text()), informed(prediction, recipes.raw)
    p = shares(prediction, recipes.raw)
    sure = 2 * np.abs(p - .5) >= s["sure"]
    return {"in": [n for n, a, b in zip(INGREDIENTS, p, sure) if b and a > .5], "out": [n for n, a, b in zip(INGREDIENTS, p, sure) if b and a < .5],
            "open": {n: float(a) for n, a, b in zip(INGREDIENTS, p, sure) if not b},
            "ranges": {int(k): np.array([interval(prediction, recipes.raw, j, v[n]) for j, n in enumerate(recipes.names)]) for k, v in s["levels"].items()}}
