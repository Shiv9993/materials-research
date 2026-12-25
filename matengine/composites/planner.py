"""Search for composites that are both stiff and tough with very few full fracture simulations.

Stiffness is exact and nearly free (`stiffness.py`), so only fracture needs a budget. Most of the search runs on a miniature specimen
that costs under one percent of a full test. The miniature is biased, and a search that trusts it ends up with designs that exploit the
bias, so a Gaussian process learns the ratio between a full test and the cheaper ones from every design tested on both. Full tests go
to the designs with the largest expected growth of the verified Pareto front. Only full tests count as results.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import norm, qmc

from .designs import K, N, ORBIT, SIZE, expand, fraction, random_designs, valid
from .evolution import best_first, offspring
from .simulator import Material, half_specimen, specimen, tensile_test


@dataclass(frozen=True)
class Test:
    """One kind of fracture test. rows=0 means the full specimen."""
    rows: int = 0
    cols: int = 0
    notch: int = 0
    rate: float = 20.0

    def build(self, pattern):
        return half_specimen(pattern, self.rows, self.cols, self.notch) if self.rows else specimen(pattern)

    def material(self, material=Material()):
        return replace(material, rate=self.rate)


MINI, HALF, FULL = Test(40, 80, 40, 400.0), Test(80, 200, 40, 400.0), Test()


class Ratio:
    """Gaussian process for log(test / cheaper test) of a design, averaged over many hyperparameter settings by their evidence.

    Two kernels are added: one over rigid fraction, stiffness and the cheap result, one over the pixels of the pattern.
    """

    def __init__(self, settings=128, seed=0):
        u = qmc.Sobol(5, seed=seed).random(settings)
        low, high = np.log([.03, .7, .03, .25, .02]), np.log([.4, 6., .3, 2., .2])
        self.smooth, self.reach, self.rough, self.pixel_reach, self.noise = np.exp(low + u * (high - low)).T
        self.x = None

    @staticmethod
    def _inputs(x, scalars):
        return np.asarray(scalars, float), np.asarray(x, float) * np.sqrt(SIZE / N ** 2)

    def _kernel(self, a, b, which=slice(None)):
        d = [((p ** 2).sum(1)[:, None] + (q ** 2).sum(1) - 2 * p @ q.T).clip(0) for p, q in zip(a, b)]
        one = lambda v: v[which][:, None, None]
        return one(self.smooth ** 2) * np.exp(-d[0] / (2 * one(self.reach ** 2))) + one(self.rough ** 2) * np.exp(-d[1] / (2 * one((self.pixel_reach / 2) ** 2)))

    def fit(self, x, scalars, y):
        self.center, self.spread = scalars.mean(0), np.maximum(scalars.std(0), [.05, .1, .1])
        self.x = self._inputs(x, (scalars - self.center) / self.spread)
        cov = self._kernel(self.x, self.x) + (self.noise ** 2)[:, None, None] * np.eye(len(x))
        lower = np.linalg.cholesky(cov)
        inverse = np.linalg.inv(lower)
        self.inv = inverse.transpose(0, 2, 1) @ inverse
        weight = self.inv.sum(1)
        total = weight.sum(1)
        self.mean = weight @ y / total                              # unknown offset with a flat prior
        rest = y[None] - self.mean[:, None]
        self.alpha = (self.inv @ rest[:, :, None])[:, :, 0]
        self.weight, self.total = weight, total
        evidence = -np.log(np.diagonal(lower, axis1=1, axis2=2)).sum(1) - .5 * np.log(total) - .5 * (rest * self.alpha).sum(1)
        best = np.argsort(-evidence)[:16]                           # the rest carries next to no weight
        for name in ("inv", "mean", "alpha", "weight", "total"):
            setattr(self, name, getattr(self, name)[best])
        self.best, self.p = best, np.exp(evidence[best] - evidence.max())
        self.p /= self.p.sum()
        return self

    def predict(self, x, scalars):
        """Mean and standard deviation of the log ratio."""
        if len(x) > 2000:
            parts = [self.predict(x[i:i + 2000], scalars[i:i + 2000]) for i in range(0, len(x), 2000)]
            return tuple(np.concatenate(p) for p in zip(*parts))
        k = self._kernel(self._inputs(x, (scalars - self.center) / self.spread), self.x, self.best)
        m = self.mean[:, None] + (k @ self.alpha[:, :, None])[:, :, 0]
        ki = k @ self.inv
        prior = (self.smooth ** 2 + self.rough ** 2 + self.noise ** 2)[self.best]
        v = prior[:, None] - (ki * k).sum(2) + (1 - ki.sum(2)) ** 2 / self.total[:, None]
        mean = self.p @ m
        return mean, np.sqrt(self.p @ (v.clip(1e-8) + (m - mean) ** 2))


def crossover(P, n, rng):
    """Children that take a random disc or band of pixels from a second parent and the rest from the first."""
    i, j = np.indices((N, N))[:, :N // 2, :N // 2]
    out = P[rng.integers(len(P), size=n)].copy()
    other = P[rng.integers(len(P), size=n)]
    for a, b in zip(out, other):
        if rng.random() < .5:                                       # nearest rows and columns to the cell edge
            region = np.minimum(i, j) < rng.integers(1, N // 2)
        else:
            c, r = rng.uniform(0, N // 2, 2), rng.uniform(1.5, 6)
            region = np.hypot(i - c[0], j - c[1]) < r
        k = np.unique(ORBIT[:N // 2, :N // 2][region])
        a[k] = b[k]
    return out


class Search:
    """The planner. Iterate `for test, designs in search:` and answer each request with `search.tell(toughness)`.

    tests: cheap to expensive; the last one is the full test whose results count.
    counts: designs per round for each test.
    """

    def __init__(self, seed=0, tests=(MINI, HALF, FULL), counts=(400, 40, 10), first=400, generation=100, population=100, stiffness=None, mix=.5):
        if stiffness is None:
            from .stiffness import youngs_modulus as stiffness
        self.tests, self.counts, self.first, self.generation, self.population, self.mix = tests, counts, first, generation, population, mix
        self.rng, self.seed, self.modulus = np.random.default_rng([seed, 11]), seed, stiffness
        self.x, self.e = np.empty((0, K), np.uint8), np.empty(0)
        self.t = np.empty((0, len(tests)))                          # log toughness in every test, NaN if not done
        self.mean, self.sd, self.stale = np.empty(0), np.empty(0), np.empty(0, bool)
        self.seen, self.order, self.links = set(), [], [None] * (len(tests) - 1)

    # ---- what is known -------------------------------------------------------------------------------------------------------------
    def _scalars(self, rows, value):
        return np.c_[fraction(self.x[rows]), np.log(self.e[rows]), value]

    def _refit(self, level):
        """Learn the ratio between test `level + 1` and test `level`."""
        rows = np.flatnonzero(np.isfinite(self.t[:, level + 1]) & np.isfinite(self.t[:, level]))
        if len(rows) >= 5:
            low = self.t[rows, level]
            self.links[level] = Ratio(seed=self.seed).fit(self.x[rows], self._scalars(rows, low), self.t[rows, level + 1] - low)
            self.stale[:] = True

    def believe(self):
        """Mean and standard deviation of the log toughness in the full test, using the best test each design has had."""
        rows = np.flatnonzero(self.stale)
        if len(rows):
            self.mean[rows], self.sd[rows] = self._believe(rows)
            self.stale[rows] = False
        return self.mean, self.sd

    def _believe(self, rows):
        mean, var = np.full(len(rows), np.nan), np.zeros(len(rows))
        for level in range(len(self.tests)):
            if level:                                               # step up from the cheaper test
                link = self.links[level - 1]
                if link is None:
                    var += .3 ** 2
                else:
                    m, s = link.predict(self.x[rows], self._scalars(rows, mean))
                    mean, var = mean + m, var + s ** 2
            measured = np.isfinite(self.t[rows, level])
            mean, var = np.where(measured, self.t[rows, level], mean), np.where(measured, 0, var)
        return mean, np.sqrt(var)

    @property
    def results(self):
        """Fully tested designs in the order they were tested: bits, (stiffness, toughness)."""
        rows = np.array(self.order, int)
        return self.x[rows], np.c_[self.e[rows], np.exp(self.t[rows, -1])]

    # ---- requests ------------------------------------------------------------------------------------------------------------------
    def _add(self, x):
        self.x = np.concatenate([self.x, x])
        self.e = np.concatenate([self.e, self.modulus(expand(x))])
        self.t = np.concatenate([self.t, np.full((len(x), len(self.tests)), np.nan)])
        self.mean, self.sd = np.r_[self.mean, np.full(len(x), np.nan)], np.r_[self.sd, np.zeros(len(x))]
        self.stale = np.r_[self.stale, np.zeros(len(x), bool)]
        self.seen.update(b.tobytes() for b in x)
        return np.arange(len(self.x) - len(x), len(self.x))

    def tell(self, toughness):
        level, rows = self.asked
        self.t[rows, level] = np.log(np.maximum(toughness, 1e2))
        self.stale[rows] = True
        if level == len(self.tests) - 1:
            self.order += list(rows)
        if level:
            self._refit(level - 1)

    def _ask(self, level, rows):
        self.asked = level, np.asarray(rows)
        return self.tests[level], self.x[rows]

    def __iter__(self):
        yield self._ask(0, self._add(random_designs(self.first, self.rng)))
        while True:
            for _ in range(max(1, round(self.counts[0] / self.generation))):
                yield self._ask(0, self._add(self._children(self.generation)))
            for level in range(1, len(self.tests)):
                rows = self._most_promising(level, self.counts[level])
                if len(rows):
                    yield self._ask(level, rows)

    def _children(self, n):
        mean, _ = self.believe()
        F = np.c_[self.e, np.exp(mean)]
        keep = best_first(F)[:self.population]
        P, F = self.x[keep], F[keep]
        out = []
        for b in crossover(P, 4 * n, self.rng) if self.mix else ():
            if len(out) < n * self.mix and valid(b) and b.tobytes() not in self.seen:
                self.seen.add(b.tobytes())
                out.append(b)
        new = offspring(P, F, n - len(out), self.seen, self.rng)
        return np.concatenate([np.array(out, np.uint8).reshape(-1, K), new])

    def _most_promising(self, level, n, samples=64):
        """Greedy batch with the largest expected growth of the front.

        For the full test the front holds verified designs only. For intermediate tests it is the front of everything known so far.
        """
        mean, sd = self.believe()
        need = np.isnan(self.t[:, level]) & np.isfinite(self.t[:, level - 1])
        rows = np.flatnonzero(need)
        if not len(rows):
            return rows
        front = np.c_[self.e, np.exp(mean)][np.array(self.order, int)] if self.order else np.empty((0, 2))
        gain = expected_growth(self.e[rows], mean[rows], sd[rows], front, 16)
        rows = rows[np.argsort(-gain, kind="stable")[:max(20 * n, 200)]]
        z = norm.ppf(qmc.Sobol(1, seed=self.rng).random(samples)[:, 0].clip(1e-4, 1 - 1e-4))
        z = np.array([self.rng.permutation(z) for _ in rows]).T     # samples x candidates
        value = np.exp(mean[rows] + sd[rows] * z)
        fronts, chosen = [front] * samples, []
        gains = np.array([growth(self.e[rows], value[s], fronts[s]) for s in range(samples)])
        for _ in range(min(n, len(rows))):
            total = gains.mean(0)
            total[chosen] = -np.inf
            i = int(np.argmax(total))
            chosen.append(i)
            for s in range(samples):
                if gains[s, i] > 0:
                    fronts[s] = _pareto(np.r_[fronts[s], [[self.e[rows[i]], value[s, i]]]])
                    gains[s] = growth(self.e[rows], value[s], fronts[s])
        return rows[chosen]


def _simulate(job):
    test, bits = job
    material = test.material()
    return tensile_test(test.build(expand(bits)), material, every=max(10, int(4000 / test.rate) // 10 * 10))[0]


def run(search, full_tests, workers=None, report=None):
    """Drive a search on CPU cores until it has done `full_tests` full tests. Returns its results."""
    with ProcessPoolExecutor(workers) as pool:
        for test, designs in search:
            search.tell(np.array(list(pool.map(_simulate, [(test, b) for b in designs]))))
            if report:
                report(test, search)
            if len(search.order) >= full_tests:
                return search.results


def _pareto(F):
    F = F[np.lexsort((-F[:, 1], -F[:, 0]))]
    best = np.maximum.accumulate(np.r_[-np.inf, F[:-1, 1]])
    return F[F[:, 1] > best]


def growth(e, t, front):
    """Hypervolume each point (e, t) alone would add to the front."""
    e, t = np.asarray(e, float), np.asarray(t, float)
    if not len(front):
        return e * t
    f = _pareto(np.asarray(front, float))[::-1]                     # increasing stiffness, decreasing toughness
    left = np.r_[0., f[:, 0]]                                       # step function: height h[k] on (left[k], left[k + 1]]
    height = np.r_[f[:, 1], 0.]
    right = np.r_[f[:, 0], np.inf]
    wide = (np.minimum(e[:, None], right) - left).clip(0)
    return (wide * (t[:, None] - height).clip(0)).sum(1)


def expected_growth(e, mean, sd, front, n=16):
    z = norm.ppf((np.arange(n) + .5) / n)
    return np.mean([growth(e, np.exp(mean + sd * q), front) for q in z], 0)
