"""DiffSyn's evaluation metrics, plus CRPS (a proper score that a collapsed prediction cannot game)."""
import warnings
from itertools import permutations

import numpy as np

# expert tolerances from DiffSyn's data/metrics.py, in the column order of Recipes.names
TOLERANCE = np.array([1.5, .05, .05, .05, .05, .05, .05, .05, 5., .05, 5., 12.])
# "element absent" plateaus excluded from DiffSyn's error on Si/Al, Al/P, Si/Ge and Si/B
ABSENT = np.array([390., 1.6, 90., 240.] + [np.inf] * 8)

_sinkhorn = None


def wasserstein(predicted, true, scale):
    """Debiased Sinkhorn divergence (blur 0.05) between two recipe sets, as in DiffSyn's paper."""
    global _sinkhorn
    import torch
    if _sinkhorn is None:
        warnings.filterwarnings("ignore", module="geomloss")
        from geomloss import SamplesLoss
        _sinkhorn = SamplesLoss("sinkhorn", blur=0.05)
    x, y = np.asarray(predicted, float) / scale, np.asarray(true, float) / scale
    if np.linalg.norm(np.maximum(x.max(0), y.max(0)) - np.minimum(x.min(0), y.min(0))) < 1e-6:
        return 0.0                                       # one identical point: geomloss divides by the diameter
    x, y = (np.repeat(a, 2, 0) if len(a) == 1 else a for a in (x, y))
    return _sinkhorn(torch.from_numpy(x.copy()), torch.from_numpy(y.copy())).item()


def coverage(predicted, true, n=200, seed=0):
    """Share of predictions close to a real recipe (precision) and of real recipes that are found (recall)."""
    if len(predicted) > n:
        predicted = predicted[np.random.RandomState(seed).choice(len(predicted), n, replace=False)]
    close = np.abs(predicted[:, None] - true[None]) < TOLERANCE
    return close.any(1).mean(), close.any(0).mean()


def mean_errors(predicted, true):
    """|mean prediction - mean recipe| of each parameter, ignoring 'element absent' values; NaN if never present."""
    def mean(x):
        x = np.where(x < ABSENT, x, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmean(x, 0)
    return np.abs(mean(predicted) - mean(true))


def crps(predicted_q, true_q):
    """Continuous ranked probability score in quantile units, averaged over parameters. Lower is better."""
    p, n = np.sort(predicted_q, 0), len(predicted_q)
    spread = ((2 * np.arange(1, n + 1) - n - 1)[:, None] * p).sum(0) / n ** 2
    return (np.abs(predicted_q[:, None] - true_q[None]).mean((0, 1)) - spread).mean()


def contradictions(raw, names, scale):
    """Share of recipes whose own ratios disagree about which elements are in the gel, e.g. a finite Si/Ge
    next to Si/B = 0. Exactly zero for published recipes; a generator that treats columns separately can fail."""
    col, top = dict(zip(names, np.asarray(raw).T)), dict(zip(names, scale))
    zero = lambda n: col[n] < 1e-3
    present = lambda n: col[n] > 0.02 * top[n]           # margin so rounding noise cannot trigger it
    silicon = np.zeros(len(raw), bool)
    for a, b in permutations(("Si/Al", "Si/Ge", "Si/B"), 2):
        silicon |= present(a) & zero(b)
    aluminium = present("Si/Al") & (col["Si/Al"] < 0.9 * top["Si/Al"]) & zero("Al/P")
    return float((silicon | aluminium).mean())
