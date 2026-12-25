"""Choosing the next experiment from a list of candidates.

A Gaussian process with a Matern-5/2 kernel, one length scale per variable, an unknown mean and an unknown output scale. Instead of
fitting one set of length scales to a handful of measurements, 256 settings are carried along and weighted by how well they explain the
data. New measurements update the factorisation in place, so a suggestion takes milliseconds.
"""
import numpy as np
from scipy.stats import norm, qmc

ROOT5 = np.sqrt(5)


class ExperimentPlanner:
    """`ask()` returns the index of the next candidate to measure, `tell(index, value)` records a result."""

    def __init__(self, candidates, maximise=False, explore=1.0, settings=256, seed=0):
        x = np.asarray(candidates, float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("candidates must be a finite two-dimensional array")
        n, d = x.shape
        spread = x.std(0)
        z = ((x - x.mean(0)) / np.where(spread > 0, spread, 1)).astype(np.float32)
        u = qmc.Sobol(d + 1, seed=seed).random(settings)
        inverse_scale = np.exp(-(norm.ppf(np.clip(u[:, :d], 0.005, 0.995)) + 0.25 * np.log(d))).astype(np.float32)
        self.noise = (10 ** (-4 + 3.3 * u[:, d])).astype(np.float32)  # noise variance relative to the signal
        self.z = z[None] * inverse_scale[:, None]
        self.n, self.settings, self.explore, self.sign = n, settings, explore, -1.0 if maximise else 1.0
        self.v = np.empty((0, settings, n), np.float32)              # Cholesky rows against all candidates
        self.ones, self.whitened = np.empty((0, settings), np.float32), np.empty((0, settings), np.float32)
        self.logdet, self.explained = np.zeros(settings), np.zeros((settings, n), np.float32)
        self.indices, self.values = [], []

    def tell(self, index, value):
        i, y = int(index), self.sign * float(value)
        if not np.isfinite(y):
            raise ValueError("a measurement must be finite")
        k = len(self.indices)
        if k == len(self.v):                                         # grow the buffers in blocks
            grow = lambda a: np.concatenate([a, np.empty((max(32, k // 2),) + a.shape[1:], np.float32)])
            self.v, self.ones, self.whitened = grow(self.v), grow(self.ones), grow(self.whitened)
        delta = self.z - self.z[:, i:i + 1]
        r = np.sqrt(np.einsum("pnd,pnd->pn", delta, delta))
        cov = (1 + ROOT5 * r + 5 / 3 * r * r) * np.exp(-ROOT5 * r)
        c = self.v[:k, :, i]
        cov = cov - np.einsum("np,npm->pm", c, self.v[:k])
        pivot = np.sqrt(np.maximum(cov[:, i] + self.noise, 1e-7))
        one, white = 1 - (c * self.ones[:k]).sum(0), y - (c * self.whitened[:k]).sum(0)
        self.v[k], self.ones[k], self.whitened[k] = cov / pivot[:, None], one / pivot, white / pivot
        self.logdet += np.log(pivot)
        self.explained += self.v[k] ** 2
        self.indices.append(i)
        self.values.append(y)

    def predict(self):
        """Mean and standard deviation at every candidate, averaged over the settings (in the units of the measurements)."""
        k = len(self.indices)
        if k < 2:
            raise ValueError("at least two measurements are needed")
        one, white = self.ones[:k].astype(float), self.whitened[:k].astype(float)
        a = (one * one).sum(0)
        mean = (one * white).sum(0) / a
        rest = white - mean * one
        ss, prior, shape = (rest * rest).sum(0), 1.5 * max(np.var(self.values), 1e-12), 1.5 + (k - 1) / 2
        evidence = -self.logdet - 0.5 * np.log(a) - shape * np.log(prior + ss / 2)
        weight = np.exp(evidence - evidence.max())
        weight /= weight.sum()
        keep = weight > 1e-4
        weight, v = weight[keep] / weight[keep].sum(), self.v[:k][:, keep]
        mu = mean[keep, None] + np.einsum("npm,np->pm", v, rest[:, keep])
        g = 1 - np.einsum("npm,np->pm", v, one[:, keep])
        scale = (prior + ss[keep] / 2) / shape
        var = scale[:, None] * np.maximum(1 - self.explained[keep] + g * g / a[keep, None], 1e-9)
        m = weight @ mu
        return self.sign * m, np.sqrt(np.maximum(weight @ (var + mu ** 2) - m ** 2, 0))

    def ask(self):
        """The unmeasured candidate with the best optimistic prediction."""
        open_ = np.setdiff1d(np.arange(self.n), self.indices)
        if not len(open_):
            raise ValueError("every candidate has been measured")
        if len(self.indices) < 2:
            return int(open_[len(open_) // 2])
        m, s = self.predict()
        return int(open_[np.argmax((self.explore * s - self.sign * m)[open_])])
