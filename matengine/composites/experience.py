"""What searches on other materials teach about a new one.

The constants of the materials change how tough a design is, but designs that are good for one material tend to be good for others. An
`Experience` holds designs that were among the best somewhere, with their cheap tests on every earlier material. Their toughness on a new
material is modelled as a mixture of what it was on the earlier ones. A few quick tests fix the mixture, and the search starts from the best
known designs instead of random ones. How much each test differs from the next better one is carried over in the same way.
"""
from pathlib import Path

import numpy as np

from .designs import K, expand
from .evolution import best_first
from .planner import Model, Search, _best_batch, expected_growth

FILE = Path(__file__).resolve().parents[2] / "models" / "experience.npz"


class Experience:
    """designs: bits, one row per design. quick: log toughness in the quick test, one column per earlier material, no gaps.
    rows, middle: the same in the middle test for some of the designs. pairs: (design, stiffness, log toughness in the middle test, the same in
    the full test, column of the material). noise: how far single quick and middle tests lie from the mixture."""

    def __init__(self, designs, quick, rows, middle, pairs, noise=(0.1, 0.15), device="cpu"):
        self.designs, self.rows, self.noise = designs, rows, noise
        self.quick, self.basis, self.level = self._mixture(quick)
        self.ratio, self.shift, self.offset = self._mixture(middle - quick[rows])
        x, e, before, after, material = pairs
        k = np.unique(material, return_inverse=True)[1]
        shift = np.bincount(k, after - before) / np.bincount(k)
        self.last = shift.mean(), shift.std(ddof=1)
        self.model = Model.of_ratio(keep=4, device=device).fit(x, Search._numbers(x, e, before - quick.mean(0)[material]), after - before - shift[k])

    @staticmethod
    def _mixture(table):
        """Mean over the materials and deviations from it, scaled so that a new material is their sum with standard normal weights, and the mean
        and the spread of the general level of a material."""
        level = table.mean(0)
        mean = (table - level).mean(1)
        return mean, (table - level - mean[:, None]) / np.sqrt(table.shape[1] - 1), (level.mean(), level.std(ddof=1))

    @classmethod
    def load(cls, path=FILE, without=(), **k):
        """The experience that comes with this package. `without`: materials to forget, for tests on them."""
        with np.load(path) as f:
            keep = ~np.isin(f["materials"], without)
            column, stay = np.cumsum(keep) - 1, keep[f["source"]]
            some = stay[f["rows"]]
            pairs = keep[f["pairs material"]]
            return cls(np.unpackbits(f["designs"][stay], axis=1)[:, :K], f["quick"][stay][:, keep].astype(float), (np.cumsum(stay) - 1)[f["rows"][some]],
                       f["middle"][some][:, keep].astype(float), (np.unpackbits(f["pairs x"][pairs], axis=1)[:, :K],
                       *[f[f"pairs {n}"][pairs].astype(float) for n in ("e", "before", "after")], column[f["pairs material"][pairs]]), **k)

    def _features(self, rows, middle=False):
        """What the unknowns of a new material (level, offset of the middle test, weights) are multiplied with."""
        if middle:
            return np.c_[np.ones((len(rows), 2)), self.basis[self.rows[rows]] + self.shift[rows]]
        return np.c_[np.ones(len(rows)), np.zeros(len(rows)), self.basis[rows]]

    def learn(self, quick, middle):
        """Mean and covariance of the unknowns, given tests on a new material: (rows, log toughness) for both kinds; middle: rows of `rows`."""
        start = np.r_[self.level[0], self.offset[0], np.zeros(self.basis.shape[1])]
        prior = np.r_[self.level[1] ** -2, self.offset[1] ** -2, np.ones(self.basis.shape[1])]
        a = np.concatenate([self._features(quick[0]) / self.noise[0], self._features(middle[0], True) / self.noise[1]])
        y = np.r_[(quick[1] - self.quick[quick[0]]) / self.noise[0], (middle[1] - (self.quick[self.rows] + self.ratio)[middle[0]]) / self.noise[1]]
        cov = np.linalg.inv(a.T @ a + np.diag(prior))
        return start + cov @ (a.T @ (y - a @ start)), cov

    def expect(self, mean, cov):
        """Quick result of every design on that material: mean, standard deviation, factor for joint samples."""
        a = self._features(np.arange(len(self.designs)))
        spread = a @ np.linalg.cholesky(cov)
        return self.quick + a @ mean, np.sqrt((spread ** 2).sum(1) + self.noise[0] ** 2), spread


class Recall(Search):
    """A search that starts from an `Experience`. recall: sizes of the first batches of quick tests, all of known designs. known: their share of
    every later batch. They are chosen by what all tests so far say about the new material. The others are new variants of the best designs."""

    def __init__(self, seed, experience, recall=(25, 10), known=1 / 3, counts=(25, 5, 1), **k):
        super().__init__(seed, counts=counts, warmup=sum(recall), **k)
        self.past, self.recall, self.known = experience, recall, known
        self.place = {b.tobytes(): i for i, b in enumerate(experience.designs)}
        self.past_e = self.estimate(expand(experience.designs))
        self.usual = Model.of_ratio(keep=4, device=self.device)
        self._learn()

    def _find(self, x):
        """Row of each design in the experience, -1 if it is not there."""
        return np.array([self.place.get(b.tobytes(), -1) for b in x], int)

    def _learn(self):
        """Fix the mixture with all tests of known designs, then what it implies for the ratio of middle and quick tests of any design."""
        past, at = self.past, self._find(self.x)
        quick, middle = np.flatnonzero((at >= 0) & ~np.isnan(self.t[:, 0])), np.flatnonzero(np.isin(at, past.rows) & ~np.isnan(self.t[:, 1]))
        self.weights, self.cov = past.learn((at[quick], self.t[quick, 0]), (np.searchsorted(past.rows, at[middle]), self.t[middle, 1]))
        self.untested = np.setdiff1d(np.arange(len(past.designs)), at)
        self.guess, self.guess_sd, self.spread = past.expect(self.weights, self.cov)
        self.known_ratio = np.full(len(past.designs) + 1, np.nan)   # the last one stands for unknown designs
        self.known_ratio[past.rows] = ratio = past.ratio + past.shift @ self.weights[2:]
        numbers = self._numbers(past.designs[past.rows], self.past_e[past.rows], self.guess[past.rows] - self.weights[0])
        self.usual.fit(past.designs[past.rows], numbers, ratio, again=hasattr(self.usual, "best"))

    def tell(self, toughness):
        super().tell(toughness)
        self._learn()
        for level in (1, 2):                                        # what is expected has changed
            if not np.isnan(self.t[:, level]).all():
                self._compare(level)
        self.belief = np.empty(0)

    # ---- the ratios between tests start from what they were on the other materials ---------------------------------------------------
    def _usual(self, level, x, e, before):
        numbers = self._numbers(x, e, before - self.weights[0])
        if level == 1:
            known, sd = self.known_ratio[self._find(x)], np.hypot(self.past.noise[1], self.cov[1, 1] ** 0.5)
            return before + self.weights[1] + np.where(np.isnan(known), self.usual.predict(x, numbers)[0], known), np.full(len(x), sd)
        mean, sd = self.past.model.predict(x, numbers)
        return before + self.past.last[0] + mean, np.hypot(sd, self.past.last[1])

    def _step(self, level, x, e, before):
        usual, sd = self._usual(level, x, e, before)
        if self.ratio[level] is None:
            return usual, sd
        mean, sd = self.ratio[level].predict(x, self._numbers(x, e, before))
        return usual + mean, sd

    def _draw(self, level, x, e, before, value, sd, n=64):
        if self.ratio[level] is None:
            return value + sd * self.rng.normal(size=(n, len(x)))
        return self._usual(level, x, e, before)[0] + self.ratio[level].sample(x, self._numbers(x, e, before), n, self.rng)

    # ---- what is tested next -----------------------------------------------------------------------------------------------------------
    def _known(self, n):
        """n known designs without a test here that together are expected to make the front grow most, given what is believed about the others."""
        r, front = self.untested, np.c_[self.e, np.exp(self._believed())]
        x, e = self.past.designs[r], self.past_e[r]
        full = self._correct(x, e, self.guess[r])
        best = np.argsort(-expected_growth(e, full, self.guess_sd[r], front), kind="stable")[:max(100, 4 * n)]
        draw = self.rng.normal(size=(64, len(self.weights))) @ self.spread[r[best]].T + self.past.noise[0] * self.rng.normal(size=(64, len(best)))
        return x[best][_best_batch(e[best], full[best] + draw, front, n)]

    def _start(self):
        for n in self.recall:
            yield self._known(n)

    def _screen(self, n):
        known = self._known(int(self.known * n))
        self.seen.update(b.tobytes() for b in known)
        return np.concatenate([known, super()._screen(n - len(known))])

    def _lessons(self, known):
        """Tested designs, and the rest of the experience with its expected results."""
        X, E, y, known, front = super()._lessons(known)
        r = self.untested
        x, e = self.past.designs[r], self.past_e[r]
        full = np.c_[e, np.exp(self._correct(x, e, self.guess[r]))]
        best = best_first(full)[:max(self.memory - len(X), 0)]
        return np.concatenate([X, x[best]]), np.r_[E, e[best]], np.r_[y, self.guess[r][best]], np.r_[known, full[best]], front
