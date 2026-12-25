"""Two-objective evolutionary search over microstructures: the paper's modified NSGA-II, compiled.

Objectives are maximised. `Archive` keeps every simulated design and the hypervolume, the area enclosed by the Pareto front.
"""
import numpy as np
from numba import njit

from .designs import _near, CORNER, HIGH, K, LOW, N, ORBIT, SIZE

NEAR = np.asarray(_near)


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _valid(b, size, near):
    f = 0
    for i in range(len(b)):
        f += size[i] * b[i]
    if f < LOW * N * N - 1e-9 or f > HIGH * N * N + 1e-9 or b[CORNER] != 1:
        return False
    if f >= 0.8 * N * N - 1e-9:
        for i in near:
            if b[i] != 1:
                return False
    return True


@njit(cache=True)
def _mutate(b, orbit, size, near):
    """The paper's operator: 86 % flip a pixel, 11 % rewrite a line, 3 % rewrite a square; repeated until the design is valid."""
    b = b.copy()
    while True:
        r = np.random.random()
        if r < 0.86:
            k = orbit[np.random.randint(N), np.random.randint(N)]
            b[k] = 1 - b[k]
        elif r < 0.97:
            y0, x0, y1, x1 = np.random.randint(N), np.random.randint(N), np.random.randint(N), np.random.randint(N)
            n, value = max(abs(y1 - y0), abs(x1 - x0)) + 1, np.random.randint(2)
            for t in range(n):
                u = t / (n - 1) if n > 1 else 0.0
                b[orbit[int(np.rint(y0 + u * (y1 - y0))), int(np.rint(x0 + u * (x1 - x0)))]] = value
        else:
            y0, x0 = np.random.randint(N), np.random.randint(N)
            s, value = np.random.randint(1, N - max(y0, x0) + 1), 1 - b[orbit[y0, x0]]
            for y in range(y0, y0 + s):
                for x in range(x0, x0 + s):
                    b[orbit[y, x]] = value
        f = 0
        for i in range(len(b)):
            f += size[i] * b[i]
        if f < LOW * N * N:
            for i in range(len(b)):
                b[i] = 1 - b[i]
            b[CORNER] = 1
        if _valid(b, size, near):
            return b


@njit(cache=True)
def rank_and_crowding(F):
    """Non-domination rank (0 is the front) and crowding distance for two maximised objectives."""
    n = len(F)
    rank, crowd = np.full(n, -1), np.zeros(n)
    order = np.argsort(-F[:, 0] - 1e-12 * F[:, 1] / (np.abs(F[:, 1]).max() + 1e-300))
    left, level = n, 0
    while left:
        best = -np.inf
        front = np.empty(n, np.int64)
        m = 0
        for i in order:                                             # sweep in decreasing first objective
            if rank[i] < 0 and F[i, 1] > best:
                best = F[i, 1]
                front[m] = i
                m += 1
        for i in range(m):
            rank[front[i]] = level
        a, b = F[front[0], 0] - F[front[m - 1], 0], F[front[m - 1], 1] - F[front[0], 1]
        for i in range(m):
            if i == 0 or i == m - 1:
                crowd[front[i]] = np.inf
            else:
                crowd[front[i]] = (F[front[i - 1], 0] - F[front[i + 1], 0]) / (a + 1e-300) + (F[front[i + 1], 1] - F[front[i - 1], 1]) / (b + 1e-300)
        left -= m
        level += 1
    return rank, crowd


def best_first(F):
    """Indices from best to worst: by rank, then by crowding distance."""
    rank, crowd = rank_and_crowding(np.asarray(F, float))
    return np.lexsort((-crowd, rank))


@njit(cache=True)
def _offspring(P, rank, crowd, n, orbit, size, near):
    out = np.empty((n, P.shape[1]), P.dtype)
    for i in range(n):                                              # binary tournament, then mutation only (no crossover)
        a, b = np.random.randint(len(P)), np.random.randint(len(P))
        if rank[b] < rank[a] or (rank[b] == rank[a] and crowd[b] > crowd[a]):
            a = b
        out[i] = _mutate(P[a], orbit, size, near)
    return out


def offspring(parents, F, n, seen, rng):
    """n new designs that are not in the set `seen` (the paper's hash table); they are added to it."""
    _seed(int(rng.integers(2 ** 31)))
    rank, crowd = rank_and_crowding(np.asarray(F, float))
    out = []
    while len(out) < n:
        for b in _offspring(parents, rank, crowd, 2 * n, ORBIT, SIZE, NEAR):
            key = b.tobytes()
            if key not in seen:
                seen.add(key)
                out.append(b)
                if len(out) == n:
                    break
    return np.array(out, np.uint8).reshape(-1, K)


def hypervolume(F):
    """Area dominated by the points, measured from the origin."""
    F = np.asarray(F, float)
    if not len(F):
        return 0.0
    F = F[np.argsort(-F[:, 0], kind="stable")]
    top = np.maximum.accumulate(F[:, 1])
    return float((top * np.diff(np.r_[F[:, 0], 0.0]) * -1).sum())


class Archive:
    """Simulated designs with their stiffness and toughness."""

    def __init__(self):
        self.x, self.f, self.seen = np.empty((0, K), np.uint8), np.empty((0, 2)), set()

    def add(self, x, f):
        self.x, self.f = np.concatenate([self.x, np.asarray(x, np.uint8)]), np.concatenate([self.f, np.asarray(f, float)])
        self.seen.update(b.tobytes() for b in np.asarray(x, np.uint8))

    def growth(self):
        """Hypervolume after each simulation."""
        out, area = np.empty(len(self.f)), 0.0
        front = np.empty((0, 2))
        for i, p in enumerate(self.f):
            if not ((front[:, 0] >= p[0]) & (front[:, 1] >= p[1])).any():
                front = np.r_[front[~((front[:, 0] <= p[0]) & (front[:, 1] <= p[1]))], p[None]]
                area = hypervolume(front)
            out[i] = area
        return out


def nsga2(start, budget, batch=10, population=100, seed=0):
    """The paper's modified NSGA-II as a generator: yields designs to simulate, receives an (n, 2) array of (stiffness, toughness)."""
    rng, archive = np.random.default_rng(seed), Archive()
    archive.add(start, (yield start))
    P, F = archive.x, archive.f
    while len(archive.x) < budget:
        new = offspring(P, F, batch, archive.seen, rng)
        f = yield new
        archive.add(new, f)
        P, F = np.concatenate([P, new]), np.concatenate([F, f])
        keep = best_first(F)[:population]
        P, F = P[keep], F[keep]
    return archive


def drive(search, evaluate):
    """Run a generator-style search to completion with a function that simulates designs."""
    try:
        x = next(search)
        while True:
            x = search.send(evaluate(x))
    except StopIteration as end:
        return end.value
