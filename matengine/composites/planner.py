"""Search for composites that are both stiff and tough with very few full fracture simulations.

* Cheap tests that keep the physics. A narrower specimen pulled faster costs 1/70 or 1/200 of a full test. Its height and both of its
  halves are kept: short or mirrored specimens overrate designs that deflect the crack, and a search quickly learns to exploit that.
* Screening. A Gaussian process on the slightly blurred pattern predicts the toughness of designs nobody has tested, so only the most
  promising of thousands of variants get a cheap test. Stiffness is computed exactly for all of them (`stiffness.py`).
* Distrust. More Gaussian processes learn the ratio between each test and the next better one. Full tests go to the designs with the
  largest expected growth of the verified Pareto front, and only full tests count as results.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import lapack, solve_triangular
from scipy.stats import norm, qmc

from .designs import K, N, ORBIT, SIZE, expand, fraction, random_designs, valid
from .evolution import best_first, offspring
from .simulator import Material, specimen, tensile_test


@dataclass(frozen=True)
class Test:
    """A notched tensile test: width of the specimen in finite elements and strain per second. The default is the full test."""
    width: int = 200
    rate: float = 20.0

    @property
    def every(self):
        """Time steps per stress sample."""
        return max(4, 2 * round(2000 / self.rate))

    def build(self, pattern):
        return specimen(pattern)[:, :self.width]

    def material(self, material=Material()):
        return replace(material, rate=self.rate)


QUICK, CLOSE, FULL = Test(80, 1600.0), Test(120, 800.0), Test()


def _blur(sigma=1.0):
    """55 x 55 matrix that maps the bits of a design to its pattern blurred by `sigma` pixels, scaled so that distances are per pixel."""
    f = np.fft.fftfreq(N)
    smooth = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (f[:, None] ** 2 + f ** 2))
    images = np.fft.ifft2(np.fft.fft2(expand(np.eye(K))) * smooth).real
    first = np.unique(ORBIT, return_index=True)[1]
    return images.reshape(K, -1)[:, first] * np.sqrt(SIZE / N ** 2)


BLUR = _blur()


class Model:
    """Gaussian process averaged over many hyperparameter settings, weighted by their evidence.

    Two kernels are added: one over a few numbers (rigid fraction, log stiffness, cheaper result), one over the blurred pattern.
    Bounds: size and reach of the first kernel, size and reach of the second, noise.
    """

    def __init__(self, low, high, settings=128, keep=4, subset=300, seed=0):
        low, high = np.log(low), np.log(high)
        self.setting = np.exp(low + qmc.Sobol(5, seed=seed).random(settings) * (high - low))
        self.keep, self.subset, self.rng = keep, subset, np.random.default_rng(seed)

    @classmethod
    def of_toughness(cls, **k):
        return cls((0.3, 1.0, 0.1, 0.05, 0.03), (4.0, 8.0, 0.6, 0.3, 0.25), **k)

    @classmethod
    def of_ratio(cls, **k):
        return cls((0.03, 0.7, 0.03, 0.05, 0.03), (0.4, 6.0, 0.3, 0.3, 0.25), **k)

    def _inputs(self, x, numbers):
        return (np.asarray(numbers, float) - self.center) / self.spread, np.asarray(x, float) @ BLUR

    @staticmethod
    def _kernels(a, b, settings):
        d0, d1 = (((p ** 2).sum(1)[:, None] + (q ** 2).sum(1) - 2 * p @ q.T).clip(0) for p, q in zip(a, b))
        for s0, r0, s1, r1, noise in settings:
            yield s0 ** 2 * np.exp(d0 * (-0.5 / r0 ** 2)) + s1 ** 2 * np.exp(d1 * (-0.5 / r1 ** 2))

    @staticmethod
    def _evidence(k, noise, y):
        """Log marginal likelihood of the data with an unknown offset."""
        lower = np.linalg.cholesky(k + noise ** 2 * np.eye(len(y)))
        one, z = solve_triangular(lower, np.c_[np.ones(len(y)), y], lower=True, check_finite=False).T
        total = one @ one
        return -np.log(np.diag(lower)).sum() - 0.5 * np.log(total) - 0.5 * (z @ z - (one @ z) ** 2 / total)

    @staticmethod
    def _solve(k, noise, y):
        """Inverse covariance, its row sums and their total, the offset (flat prior) and the weights of the data."""
        lower, _ = lapack.dpotrf(k + noise ** 2 * np.eye(len(y)), lower=1)
        inv, _ = lapack.dpotri(lower, lower=1)
        inv = np.tril(inv) + np.tril(inv, -1).T
        ones = inv.sum(0)
        total = ones.sum()
        offset = ones @ y / total
        return inv, ones, total, offset, inv @ (y - offset)

    def fit(self, x, numbers, y):
        self.center, self.spread = numbers.mean(0), np.maximum(numbers.std(0), 0.05)
        self.data = self._inputs(x, numbers)
        some = self.rng.permutation(len(y))[:self.subset]
        part = [d[some] for d in self.data]
        evidence = np.array([self._evidence(k, s[4], y[some]) for k, s in zip(self._kernels(part, part, self.setting), self.setting)])
        best = np.argsort(-evidence)[:self.keep]                    # the rest carries little weight
        self.p = np.exp(evidence[best] - evidence.max())
        self.p /= self.p.sum()
        self.best = self.setting[best]
        self.solved = [self._solve(k, s[4], y) for k, s in zip(self._kernels(self.data, self.data, self.best), self.best)]
        return self

    def predict(self, x, numbers):
        """Mean and standard deviation at each design."""
        if len(x) > 1000:
            parts = [self.predict(x[i:i + 1000], numbers[i:i + 1000]) for i in range(0, len(x), 1000)]
            return tuple(np.concatenate(p) for p in zip(*parts))
        mean, var = [], []
        for k, s, (inv, ones, total, offset, alpha) in zip(self._kernels(self._inputs(x, numbers), self.data, self.best), self.best, self.solved):
            ki = k @ inv
            mean.append(offset + k @ alpha)
            var.append(s[0] ** 2 + s[2] ** 2 + s[4] ** 2 - (ki * k).sum(1) + (1 - k @ ones) ** 2 / total)
        mean, var = np.array(mean), np.array(var).clip(1e-8)
        m = self.p @ mean
        return m, np.sqrt(self.p @ (var + (mean - m) ** 2))

    def sample(self, x, numbers, n, rng):
        """n joint samples at all designs, shape (n, len(x))."""
        z, out = self._inputs(x, numbers), []
        for c, k, own, s, (inv, ones, total, offset, alpha) in zip(rng.multinomial(n, self.p), self._kernels(z, self.data, self.best),
                                                                   self._kernels(z, z, self.best), self.best, self.solved):
            if c:
                rest = 1 - k @ ones
                cov = own - k @ inv @ k.T + np.outer(rest, rest) / total + (s[4] ** 2 + 1e-6) * np.eye(len(x))
                out.append(offset + k @ alpha + rng.normal(size=(c, len(x))) @ np.linalg.cholesky(cov).T)
        return np.concatenate(out)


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
    counts: designs per round for each test. The first test runs in batches of `batch`, each chosen from `variants` new variants.
    first, warmup: random designs at the start, and cheapest tests in the first round.
    """

    def __init__(self, seed=0, tests=(QUICK, CLOSE, FULL), counts=(400, 40, 10), first=200, warmup=0, batch=100, variants=2000, parents=100,
                 depth=1, stiffness=None, estimate=None):
        if stiffness is None:
            from .stiffness import youngs_modulus as stiffness, fast_modulus as estimate
        self.tests, self.counts, self.first, self.warmup, self.batch, self.variants, self.parents = tests, counts, first, warmup, batch, variants, parents
        self.depth = depth
        self.rng, self.modulus, self.estimate = np.random.default_rng([seed, 11]), stiffness, estimate or stiffness
        self.x, self.e = np.empty((0, K), np.uint8), np.empty(0)    # tested designs and their stiffness
        self.t = np.empty((0, len(tests)))                          # log toughness in every test, NaN if not done
        self.seen, self.order = set(), []
        self.base = Model.of_toughness(seed=seed)                   # result of the first test, from the pattern alone
        self.links = [Model.of_ratio(seed=seed + 1 + i) for i in range(len(tests) - 1)]     # log ratio of each test to the one before
        self.fitted = [False] * len(tests)

    # ---- what is known -------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _numbers(x, e, *more):
        return np.stack([fraction(x), np.log(e), *more], 1)

    def _refit(self, level):
        done = np.isfinite(self.t[:, level])
        if level == 0:
            y = self.t[done, 0]
            numbers = self._numbers(self.x[done], self.e[done])
            trend = np.c_[np.ones(len(y)), numbers, numbers ** 2]
            rest = y - trend @ np.linalg.lstsq(trend, y, rcond=None)[0]
            self.base.fit(self.x[done], numbers, y - rest + rest.clip(-0.8))        # a few hopeless designs must not dominate the fit
        else:
            done &= np.isfinite(self.t[:, level - 1])
            if done.sum() < 5:
                return
            low = self.t[done, level - 1]
            self.links[level - 1].fit(self.x[done], self._numbers(self.x[done], self.e[done], low), self.t[done, level] - low)
        self.fitted[level] = True

    def _step_up(self, level, x, e, value):
        """Mean and standard deviation of the log toughness in test `level`, given the one in the test before."""
        if not self.fitted[level]:
            return value, np.full(len(x), 0.2)
        m, s = self.links[level - 1].predict(x, self._numbers(x, e, value))
        return value + m, s

    def believe(self):
        """Expected log toughness of every tested design in the full test."""
        mean = np.full(len(self.x), np.nan)
        for level in range(len(self.tests)):
            if level:
                known = np.isfinite(mean)
                mean[known] = self._step_up(level, self.x[known], self.e[known], mean[known])[0]
            mean = np.where(np.isfinite(self.t[:, level]), self.t[:, level], mean)
        return mean

    @property
    def results(self):
        """Fully tested designs in the order they were tested: bits, (stiffness, toughness)."""
        rows = np.array(self.order, int)
        return self.x[rows], np.c_[self.e[rows], np.exp(self.t[rows, -1])]

    # ---- requests ------------------------------------------------------------------------------------------------------------------
    def _add(self, x, e):
        self.x, self.e = np.concatenate([self.x, x]), np.concatenate([self.e, e])
        self.t = np.concatenate([self.t, np.full((len(x), len(self.tests)), np.nan)])
        self.seen.update(b.tobytes() for b in x)
        return np.arange(len(self.x) - len(x), len(self.x))

    def tell(self, toughness):
        level, rows = self.asked
        self.t[rows, level] = np.log(np.maximum(toughness, 1e2))
        if level == len(self.tests) - 1:
            self.order += list(rows)
        self._refit(level)

    def _ask(self, level, rows):
        self.asked = level, np.asarray(rows)
        return self.tests[level], self.x[rows]

    def __iter__(self):
        x = random_designs(self.first, self.rng)
        yield self._ask(0, self._add(x, self.modulus(expand(x))))
        cheap = max(self.warmup, self.counts[0])
        while True:
            for _ in range(max(1, round(cheap / self.batch))):
                yield self._ask(0, self._add(*self._screen(self.batch)))
            cheap = self.counts[0]
            for level in range(1, len(self.tests)):
                rows = self._promote(level, self.counts[level])
                if len(rows):
                    yield self._ask(level, rows)

    def _variants(self, P, F, seen):
        """New variants of the designs P, half by crossover and half by the paper's mutations."""
        new = []
        for b in crossover(P, self.variants, self.rng):
            if len(new) < self.variants // 2 and valid(b) and b.tobytes() not in seen:
                seen.add(b.tobytes())
                new.append(b)
        return np.concatenate([np.array(new, np.uint8).reshape(-1, K), offspring(P, F, self.variants - len(new), seen, self.rng)])

    def _screen(self, n):
        """The n most promising of many new variants of the best designs so far."""
        known = np.c_[self.e, np.exp(self.believe())]
        keep = best_first(known)[:self.parents]
        P, F, seen = self.x[keep], known[keep], set(self.seen)
        x, e, up, gain = np.empty((0, K), np.uint8), np.empty(0), np.empty(0), np.empty(0)
        for step in range(self.depth):
            if step:                                                # breed the best untested variants, too
                keep = best_first(np.r_[known, np.c_[e, np.exp(mean)]])[:self.parents]
                P, F = np.concatenate([self.x, x])[keep], np.r_[known, np.c_[e, np.exp(mean)]][keep]
            new = self._variants(P, F, seen)
            ne = self.estimate(expand(new))
            nm, sd = self.base.predict(new, self._numbers(new, ne))
            nu = self._above(0, new, ne, nm)
            x, e, up, gain = np.concatenate([x, new]), np.r_[e, ne], np.r_[up, nu], np.r_[gain, expected_growth(ne, nm + nu, sd, known)]
            mean = nm + nu if not step else np.r_[mean, nm + nu]
            some = np.argsort(-gain, kind="stable")[:4 * n]
            x, e, up, gain, mean = x[some], e[some], up[some], gain[some], mean[some]
        x, up = x[:2 * n], up[:2 * n]                               # the finalists get their exact stiffness
        e = self.modulus(expand(x))
        pick = _best_batch(e, self.base.sample(x, self._numbers(x, e), 64, self.rng) + up, known, n)
        return x[pick], e[pick]

    def _above(self, level, x, e, value):
        """What the better tests are expected to add to a log toughness in test `level`."""
        top = value
        for higher in range(level + 1, len(self.tests)):
            top = self._step_up(higher, x, e, top)[0]
        return top - value

    def _promote(self, level, n):
        """The n designs whose next better test has the largest expected growth: of the verified front if it is the full test, else of
        the front of everything believed so far."""
        rows = np.flatnonzero(np.isnan(self.t[:, level]) & np.isfinite(self.t[:, level - 1]))
        if not len(rows):
            return rows
        front = self.results[1] if level == len(self.tests) - 1 else np.c_[self.e, np.exp(self.believe())]
        value = self.t[rows, level - 1]
        mean, sd = self._step_up(level, self.x[rows], self.e[rows], value)
        up = self._above(level, self.x[rows], self.e[rows], mean)
        some = np.argsort(-expected_growth(self.e[rows], mean + up, sd, front), kind="stable")[:max(10 * n, 200)]
        rows, value, up, mean = rows[some], value[some], up[some], mean[some]
        if self.fitted[level]:
            draw = value + self.links[level - 1].sample(self.x[rows], self._numbers(self.x[rows], self.e[rows], value), 64, self.rng)
        else:
            draw = mean + 0.2 * self.rng.normal(size=(64, len(rows)))
        return rows[_best_batch(self.e[rows], draw + up, front, n)]


def _best_batch(e, log_toughness, front, n):
    """Greedy choice of n designs that together make the front grow most, averaged over joint samples (rows of `log_toughness`)."""
    value, chosen = np.exp(log_toughness), []
    fronts = [_pareto(front)] * len(value)
    gains = np.array([growth(e, v, f) for v, f in zip(value, fronts)])
    for _ in range(min(n, len(e))):
        total = gains.mean(0)
        total[chosen] = -np.inf
        i = int(np.argmax(total))
        chosen.append(i)
        for s in np.flatnonzero(gains[:, i] > 0):
            fronts[s] = _pareto(np.r_[fronts[s], [[e[i], value[s, i]]]])
            gains[s] = growth(e, value[s], fronts[s])
    return chosen


def _simulate(job):
    test, bits = job
    return tensile_test(test.build(expand(bits)), test.material(), every=test.every)[0]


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
    F = np.asarray(F, float).reshape(-1, 2)
    F = F[np.lexsort((-F[:, 1], -F[:, 0]))]
    best = np.maximum.accumulate(np.r_[-np.inf, F[:-1, 1]])
    return F[F[:, 1] > best]


def growth(e, t, front):
    """Hypervolume each point (e, t) alone would add to the front."""
    e, t = np.asarray(e, float), np.asarray(t, float)
    if not len(front):
        return e * t
    f = _pareto(front)[::-1]                                        # increasing stiffness, decreasing toughness
    left = np.r_[0., f[:, 0]]                                       # step function: height h[k] on (left[k], left[k + 1]]
    height = np.r_[f[:, 1], 0.]
    right = np.r_[f[:, 0], np.inf]
    wide = (np.minimum(e[:, None], right) - left).clip(0)
    return (wide * (t[:, None] - height).clip(0)).sum(1)


def expected_growth(e, mean, sd, front, n=16):
    z, front = norm.ppf((np.arange(n) + .5) / n), _pareto(front)
    return np.mean([growth(e, np.exp(mean + sd * q), front) for q in z], 0)
