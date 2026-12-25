"""Search for composites that are both stiff and tough with very few full fracture simulations.

* Cheap tests that keep the physics. A narrower specimen pulled faster costs 1/125 (QUICK) or 1/27 (MIDDLE) of a full test. Its height and
  both of its halves are kept: short or mirrored specimens overrate designs that deflect the crack, and a search learns to exploit that.
* Screening. A Gaussian process on the pattern predicts the toughness of designs nobody has tested. Every batch of quick tests is chosen
  from thousands of new variants, bred over several generations. Their stiffness is computed, not predicted (`stiffness.py`).
* Large steps. In most variants a whole rectangle of the pattern changes at once. Part of every batch is tested whatever the model says,
  because it underrates what it has not seen.
* Distrust. More Gaussian processes learn the ratio between each test and the next better one. Better tests go to the designs with the
  largest expected growth of the verified Pareto front, and only full tests count as results.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import lapack, solve_triangular
from scipy.stats import norm, qmc

from .designs import CORNER, K, N, ORBIT, SIZE, expand, fraction, random_designs, valid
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


QUICK, MIDDLE, FULL = Test(80, 1600.0), Test(120, 400.0), Test()


def _blur(sigma):
    """55 x 55 matrix that maps the bits of a design to its pattern blurred by `sigma` pixels, scaled so that distances are per pixel."""
    f = np.fft.fftfreq(N)
    smooth = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (f[:, None] ** 2 + f ** 2))
    images = np.fft.ifft2(np.fft.fft2(expand(np.eye(K))) * smooth).real
    first = np.unique(ORBIT, return_index=True)[1]
    return images.reshape(K, -1)[:, first] * np.sqrt(SIZE / N ** 2)


BLURRED, SHARP = _blur(1.0), _blur(0.0)


class Model:
    """Gaussian process averaged over many hyperparameter settings, weighted by their evidence.

    It adds up kernels over a few numbers (rigid fraction, log stiffness, cheaper result), over the blurred pattern and, optionally, over
    the sharp pattern. Bounds: size and reach of each kernel in this order, then the noise.
    """

    def __init__(self, low, high, settings=128, keep=4, subset=300, seed=0):
        low, high = np.log(low), np.log(high)
        self.setting = np.exp(low + qmc.Sobol(len(low), seed=seed).random(settings) * (high - low))
        self.patterns = (BLURRED, SHARP)[:(len(low) - 3) // 2]
        self.keep, self.subset, self.rng = keep, subset, np.random.default_rng(seed)

    @classmethod
    def of_toughness(cls, **k):
        return cls((0.3, 1.0, 0.1, 0.05, 0.05, 0.05, 0.03), (4.0, 8.0, 0.6, 0.3, 0.4, 0.3, 0.2), settings=256, **k)

    @classmethod
    def of_ratio(cls, **k):
        return cls((0.03, 0.7, 0.03, 0.05, 0.08), (0.2, 6.0, 0.2, 0.3, 0.2), **{"keep": 16, **k})     # many settings: it starts from one result

    def _inputs(self, x, numbers):
        return [(np.asarray(numbers, float) - self.center) / self.spread] + [np.asarray(x, float) @ m for m in self.patterns]

    @staticmethod
    def _kernels(a, b, settings):
        d = [((p ** 2).sum(1)[:, None] + (q ** 2).sum(1) - 2 * p @ q.T).clip(0) for p, q in zip(a, b)]
        for s in settings:
            yield sum(size ** 2 * np.exp(k * (-0.5 / reach ** 2)) for k, size, reach in zip(d, s[::2], s[1::2]))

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
        evidence = np.array([self._evidence(k, s[-1], y[some]) for k, s in zip(self._kernels(part, part, self.setting), self.setting)])
        best = np.argsort(-evidence)[:self.keep]                    # the rest carries little weight
        self.p = np.exp(evidence[best] - evidence.max())
        self.p /= self.p.sum()
        self.best = self.setting[best]
        self.solved = [self._solve(k, s[-1], y) for k, s in zip(self._kernels(self.data, self.data, self.best), self.best)]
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
            var.append((s[::2] ** 2).sum() - (ki * k).sum(1) + (1 - k @ ones) ** 2 / total)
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
                cov = own - k @ inv @ k.T + np.outer(rest, rest) / total + (s[-1] ** 2 + 1e-6) * np.eye(len(x))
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


def redraw(P, n, rng):
    """Variants of the designs P with one rectangle drawn anew: solid, striped, its blocks grown or shrunk by a pixel, or copied from another
    place of the same or another design."""
    whole = expand(P).astype(bool)
    beside = np.stack([np.roll(whole, s, a) for s in (1, -1) for a in (1, 2)])
    grown, shrunk = whole | beside.any(0), whole & beside.all(0)
    parents = rng.integers(len(P), size=n)
    out = P[parents].copy()
    for b, k in zip(out, parents):
        i, j = rng.integers(0, N // 2, 2)
        i, j = np.mgrid[i:rng.integers(i, N // 2) + 1, j:rng.integers(j, N // 2) + 1]
        how = rng.integers(4)
        if how == 0:
            value = np.full(i.shape, rng.integers(0, 2))
        elif how == 1:                                              # horizontal, vertical or diagonal
            period = rng.choice([2, 2, 3, 4])
            value = ((i, j, i + j)[rng.choice(3, p=[0.4, 0.4, 0.2])] + rng.integers(period)) % period < rng.integers(1, period)
        elif how == 2:
            value = (grown if rng.random() < 0.5 else shrunk)[k][i, j]
        else:
            source, (di, dj) = whole[k if rng.random() < 0.5 else rng.integers(len(P))], rng.integers(-4, 5, 2)
            value = source[(i + di) % N, (j + dj) % N]
        b[ORBIT[i, j]] = value
        b[CORNER] = 1
    return out


class Search:
    """The planner. Iterate `for test, designs in search:` and answer each request with `search.tell(toughness)`.

    tests, counts: the tests from cheap to expensive, and how many designs each gets per round. Only results of the last one count.
    first, warmup: random designs at the start, and quick tests before the first better one. Batches grow with experience within `batch`.
    variants, depth, parents: every batch is chosen from `depth` generations of `variants` new designs bred from the `parents` best.
    redrawn: share of the variants in which a whole rectangle changes. Small changes alone get stuck.
    unscreened: share of every batch that is tested whatever the model says, because it underrates what it has not seen.
    memory: the model learns from at most this many designs, the best ones and the latest ones (which include its mistakes).
    """

    def __init__(self, seed=0, tests=(QUICK, MIDDLE, FULL), counts=(400, 20, 2), first=50, warmup=800, batch=(25, 200), variants=500, depth=6, parents=100,
                 redrawn=0.6, unscreened=0.3, memory=1500, stiffness=None, estimate=None):
        if stiffness is None:
            from .stiffness import youngs_modulus as stiffness, fast_modulus as estimate
        self.tests, self.counts, self.first, self.warmup, self.batch = tests, counts, first, warmup, batch
        self.variants, self.depth, self.parents, self.redrawn, self.unscreened, self.memory = variants, depth, parents, redrawn, unscreened, memory
        self.seed, self.rng, self.modulus, self.estimate = seed, np.random.default_rng([seed, 11]), stiffness, estimate or stiffness
        self.x, self.e = np.empty((0, K), np.uint8), np.empty(0)    # tested designs and their stiffness
        self.t = np.empty((0, len(tests)))                          # log toughness in every test, NaN if not done
        self.seen, self.order = set(), []
        self.ratio = [None] * len(tests)                            # models of the log ratio of each test to the one before

    # ---- what is known -------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _numbers(x, e, *more):
        return np.stack([fraction(x), np.log(e), *more], 1)

    def _step(self, level, x, e, before):
        """Mean and standard deviation of the log toughness in test `level`, given the one in the test before."""
        if self.ratio[level] is None:
            return before, np.full(len(x), 0.2)
        mean, sd = self.ratio[level].predict(x, self._numbers(x, e, before))
        return before + mean, sd

    def _correct(self, x, e, value, level=0):
        """Expected log toughness in the full test, given the one in test `level`."""
        for higher in range(level + 1, len(self.tests)):
            value = self._step(higher, x, e, value)[0]
        return value

    def _believed(self):
        """Expected log toughness of every tested design in the full test, from the best test it had."""
        mean = self.t[:, 0]
        for level in range(1, len(self.tests)):
            mean = np.where(np.isnan(self.t[:, level]), self._step(level, self.x, self.e, mean)[0], self.t[:, level])
        return mean

    @property
    def results(self):
        """Fully tested designs in the order they were tested: bits, (stiffness, toughness)."""
        rows = np.array(self.order, int)
        return self.x[rows], np.c_[self.e[rows], np.exp(self.t[rows, -1])]

    # ---- requests ------------------------------------------------------------------------------------------------------------------
    def _add(self, x):
        self.x, self.e = np.concatenate([self.x, x]), np.concatenate([self.e, self.modulus(expand(x))])
        self.t = np.concatenate([self.t, np.full((len(x), len(self.tests)), np.nan)])
        self.seen.update(b.tobytes() for b in x)
        return np.arange(len(self.x) - len(x), len(self.x))

    def _ask(self, level, rows):
        self.asked = level, rows
        return self.tests[level], self.x[rows]

    def tell(self, toughness):
        level, rows = self.asked
        self.t[rows, level] = np.log(np.maximum(toughness, 1e2))
        if level == len(self.tests) - 1:
            self.order += list(rows)
        if level:
            done = ~np.isnan(self.t[:, level])
            x, e, before = self.x[done], self.e[done], self.t[done, level - 1]
            self.ratio[level] = Model.of_ratio(seed=self.seed + level).fit(x, self._numbers(x, e, before), self.t[done, level] - before)

    def __iter__(self):
        yield self._ask(0, self._add(random_designs(self.first, self.rng)))
        goal = self.warmup
        while True:
            while len(self.x) < goal:
                n = int(np.clip(len(self.x) // 8, *self.batch))
                yield self._ask(0, self._add(self._screen(min(n, goal - len(self.x)))))
            for level in range(1, len(self.tests)):
                due = self.counts[level] * len(self.x) // self.counts[0] - (~np.isnan(self.t[:, level])).sum()
                yield self._ask(level, self._choose(level, due))
            goal = len(self.x) + self.counts[0]

    def _variants(self, P, F, n, seen):
        """n new variants of the designs P: redrawn rectangles, crossover and the paper's mutations."""
        new, m = [], round(self.redrawn * n)
        for source, goal in ((redraw, m), (crossover, m + (n - m) // 2)):
            for b in source(P, 2 * n, self.rng):
                if len(new) < goal and b.tobytes() not in seen and valid(b):
                    seen.add(b.tobytes())
                    new.append(b)
        return np.concatenate([np.array(new, np.uint8).reshape(-1, K), offspring(P, F, n - len(new), seen, self.rng)])

    def _screen(self, n):
        """n variants of the best designs: a few at random, the others chosen from many by their predicted toughness."""
        known = np.c_[self.e, np.exp(self._believed())]
        rows = np.arange(len(known))
        if len(rows) > self.memory:
            rows = np.union1d(best_first(known)[:self.memory * 2 // 3], rows[-self.memory // 3:])
        X, E, y, known, seen = self.x[rows], self.e[rows], self.t[rows, 0], known[rows], set(self.seen)
        best = best_first(known)[:self.parents]
        free = self._variants(X[best], known[best], round(self.unscreened * n), seen)
        n -= len(free)
        numbers = self._numbers(X, E)
        trend = np.c_[np.ones(len(y)), numbers, numbers ** 2]
        rest = y - trend @ np.linalg.lstsq(trend, y, rcond=None)[0]
        model = Model.of_toughness(seed=self.seed).fit(X, numbers, y - rest + rest.clip(-0.8))      # hopeless designs must not dominate the fit
        x, e, mean, gain = X[:0], E[:0], E[:0], E[:0]
        for _ in range(self.depth):                                 # breed the best designs, tested or not
            f = np.r_[known, np.c_[e, np.exp(mean)]]
            best = best_first(f)[:self.parents]
            new = self._variants(np.concatenate([X, x])[best], f[best], self.variants, seen)
            ne = self.estimate(expand(new))
            quick, sd = model.predict(new, self._numbers(new, ne))
            nm = self._correct(new, ne, quick)
            x, e, mean, gain = np.concatenate([x, new]), np.r_[e, ne], np.r_[mean, nm], np.r_[gain, expected_growth(ne, nm, sd, known)]
            best = np.argsort(-gain, kind="stable")[:4 * n]
            x, e, mean, gain = x[best], e[best], mean[best], gain[best]
        x, e = x[:2 * n], e[:2 * n]
        draw = model.sample(x, self._numbers(x, e), 64, self.rng)
        quick = draw.mean(0)
        return np.concatenate([x[_best_batch(e, draw + self._correct(x, e, quick) - quick, known, n)], free])

    def _choose(self, level, n):
        """The n designs whose next better test is expected to make the verified front grow most."""
        rows = np.flatnonzero(np.isnan(self.t[:, level]) & ~np.isnan(self.t[:, level - 1]))
        x, e, before, front = self.x[rows], self.e[rows], self.t[rows, level - 1], self.results[1]
        value, sd = self._step(level, x, e, before)
        mean = self._correct(x, e, value, level)
        some = np.argsort(-expected_growth(e, mean, sd, front), kind="stable")[:max(10 * n, 200)]
        rows, x, e, before, value, mean, sd = rows[some], x[some], e[some], before[some], value[some], mean[some], sd[some]
        if self.ratio[level] is None:
            draw = value + sd * self.rng.normal(size=(64, len(rows)))
        else:
            draw = before + self.ratio[level].sample(x, self._numbers(x, e, before), 64, self.rng)
        return rows[_best_batch(e, draw + mean - value, front, n)]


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
