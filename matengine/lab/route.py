"""Shortest path for a measuring head: visit every contact once from a fixed start, end anywhere.

`plan` runs 2-opt and Or-opt moves over nearest-neighbour lists, then escapes local optima with small double-bridge kicks. The open path
is handled as a closed tour through a dummy node that costs nothing to reach. `greedy` and `noisy_greedy` are the two planners used by
Siemenn et al. (arXiv:2411.09892), there called Dijkstra and noisy Dijkstra: always go to the closest unvisited contact, with or without
random noise on the distances.
"""
from itertools import permutations

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _greedy(D, start, noise, u):
    n = len(D)
    used, path = np.zeros(n, np.bool_), np.empty(n, np.int64)
    path[0], used[start], length, here = start, True, 0.0, start
    for i in range(1, n):
        best, j = 1e300, -1
        for k in range(n):
            if not used[k]:
                d = D[here, k] * (1 + noise * u[i, k])
                if d < best:
                    best, j = d, k
        length += D[here, j]
        used[j], path[i], here = True, j, j
    return path, length


def greedy(D, start=0):
    """The paper's "Dijkstra": repeatedly move to the closest unvisited point."""
    return _greedy(D, start, 0.0, np.zeros_like(D))


def noisy_greedy(D, start=0, generations=1000, noise=0.02, seed=0):
    """The paper's planner: `generations` greedy paths on randomly perturbed distances (Eq. 3), keep the shortest."""
    rng = np.random.default_rng(seed)
    return min((_greedy(D, start, noise, rng.uniform(-1, 1, D.shape)) for _ in range(generations)), key=lambda r: r[1])


@njit(cache=True)
def path_length(D, order):
    s = 0.0
    for i in range(len(order) - 1):
        s += D[order[i], order[i + 1]]
    return s


@njit(cache=True)
def _reverse(tour, pos, i, j):
    """Reverse the cyclic index range i..j."""
    n = len(tour)
    for _ in range(((j - i + n) % n + 1) // 2):
        a, b = tour[i], tour[j]
        tour[i], tour[j], pos[b], pos[a] = b, a, i, j
        i = i + 1 if i + 1 < n else 0
        j = j - 1 if j > 0 else n - 1


@njit(cache=True)
def _improve(a, D, near, tour, pos, touched):
    """Apply the first improving 2-opt or Or-opt move at node a. Returns its gain and how many nodes in `touched` changed neighbours."""
    n, i = len(tour), pos[a]
    for side in range(2):                                           # 2-opt: replace the edge after (0) or before (1) a
        b = tour[(i + 1) % n] if side == 0 else tour[i - 1]
        ab = D[a, b]
        for c in near[a]:
            g = ab - D[a, c]
            if g <= 1e-10:
                break
            e = tour[(pos[c] + 1) % n] if side == 0 else tour[pos[c] - 1]
            gain = g + D[c, e] - D[b, e]
            if gain > 1e-9:
                if side == 0:
                    _reverse(tour, pos, pos[b], pos[c])
                else:
                    _reverse(tour, pos, i, pos[e])
                touched[0], touched[1], touched[2], touched[3] = a, b, c, e
                return gain, 4
    for size in range(1, 4):                                        # Or-opt: move a segment of up to three nodes; a ends up next to c
        for side in range(2):                                       # the segment runs forward (0) or backward (1) from a
            first = i if side == 0 else (i - size + 1) % n
            last = (first + size - 1) % n
            p, q, e = tour[first - 1], tour[(last + 1) % n], tour[last] if side == 0 else tour[first]
            if p == q:
                continue
            removed = D[p, tour[first]] + D[tour[last], q] - D[p, q]
            for c in near[a]:
                g = removed - D[a, c]
                if g <= 1e-10:
                    break
                if (pos[c] - first + n) % n < size:
                    continue
                for way in range(2):                                # insert between c and its successor (0) or predecessor (1)
                    if way == 0:
                        x = q if c == p else tour[(pos[c] + 1) % n]
                    else:
                        x = p if c == q else tour[pos[c] - 1]
                    if size == 1 and (c == p and way == 0 or c == q and way == 1):
                        continue
                    gain = g + D[c, x] - D[e, x]
                    if gain > 1e-9:
                        u, v = (c, x) if way == 0 else (x, c)       # the edge being opened, in tour order
                        head, tail = (a, e) if way == 0 else (e, a)
                        if not (u == p and v == q):
                            if (pos[u] - first + n) % n <= (first - pos[v] + n) % n + size:
                                _reverse(tour, pos, first, pos[u])  # move forward over q..u
                                _reverse(tour, pos, first, pos[q])
                            else:
                                h = pos[v]                          # move backward over v..p
                                _reverse(tour, pos, h, last)
                                _reverse(tour, pos, pos[p], last)
                        if tour[(pos[u] + 1) % n] != head:
                            _reverse(tour, pos, pos[tail], pos[head])
                        for k, y in enumerate((p, q, a, e, c, x)):
                            touched[k] = y
                        return gain, 6
    return 0.0, 0


@njit(cache=True)
def _cycle_length(D, tour):
    s = D[tour[-1], tour[0]]
    for i in range(len(tour) - 1):
        s += D[tour[i], tour[i + 1]]
    return s


@njit(cache=True)
def _descend(D, near, tour, pos, stack, top, queued, check):
    """Improve until no queued node has a gainful move; `check` recomputes every gain from scratch."""
    total, touched = 0.0, np.empty(6, np.int64)
    while top > 0:
        top -= 1
        a = stack[top]
        queued[a] = False
        while True:
            before = _cycle_length(D, tour) if check else 0.0
            gain, m = _improve(a, D, near, tour, pos, touched)
            if m == 0:
                break
            if check and abs(before - _cycle_length(D, tour) - gain) > 1e-6:
                raise ValueError("a move did not change the length by its computed gain")
            total += gain
            for k in range(m):
                y = touched[k]
                if not queued[y] and y != a:
                    stack[top] = y
                    top += 1
                    queued[y] = True
    return total


@njit(cache=True)
def _search(D, near, tour, kicks, seed, check):
    np.random.seed(seed)
    n = len(tour)
    pos, stack, queued = np.empty(n, np.int64), np.empty(n + 8, np.int64), np.ones(n, np.bool_)
    pos[tour] = np.arange(n)
    stack[:n] = tour
    _descend(D, near, tour, pos, stack, n, queued, check)
    best, best_pos = tour.copy(), pos.copy()
    if n < 8:
        return best
    longest = min(30, (n - 2) // 2)
    for _ in range(kicks):                                          # swap two short neighbouring segments, repair, keep if not worse
        i, a, b = np.random.randint(n), np.random.randint(1, longest + 1), np.random.randint(1, longest + 1)
        i1, m, e = (i + 1) % n, (i + a) % n, (i + a + b) % n
        A, B, C, E, F, G = tour[i], tour[i1], tour[m], tour[(m + 1) % n], tour[e], tour[(e + 1) % n]
        gain = D[A, B] + D[C, E] + D[F, G] - D[A, E] - D[F, B] - D[C, G]
        _reverse(tour, pos, i1, m)
        _reverse(tour, pos, (m + 1) % n, e)
        _reverse(tour, pos, i1, e)
        top = 0
        for y in (A, B, C, E, F, G):
            if not queued[y]:
                stack[top] = y
                top += 1
                queued[y] = True
        gain += _descend(D, near, tour, pos, stack, top, queued, check)
        if gain >= -1e-12:
            best[:], best_pos[:] = tour, pos
        else:
            tour[:], pos[:] = best, best_pos
    return best


def distances(points):
    """Euclidean distance matrix of an (n, 2) array."""
    p = np.asarray(points, float)
    return np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))


def plan(D, start=0, kicks=3000, seed=0, check=False):
    """Shortest open path found from `start` through all points. D: symmetric distance matrix. Returns (order, length)."""
    D = np.ascontiguousarray(D, float)
    n = len(D)
    if n < 4:
        order = min(([start, *p] for p in permutations([i for i in range(n) if i != start])), key=lambda p: path_length(D, np.array(p)))
        return np.array(order), float(path_length(D, np.array(order)))
    E = np.zeros((n + 1, n + 1))                                    # the dummy node n closes the path and must sit next to the start
    E[:n, :n] = D
    E[n, start] = E[start, n] = -1e5
    near = np.argsort(E + np.eye(n + 1) * 1e9, 1, kind="stable")[:, :min(10, n)].astype(np.int64)
    tour = _search(E, near, np.r_[_greedy(D, start, 0.0, np.zeros_like(D))[0], n].astype(np.int64), kicks, seed, check)
    order = np.roll(tour, -int(np.flatnonzero(tour == n)[0]))[1:]
    order = np.ascontiguousarray(order if order[0] == start else order[::-1])
    return order, float(path_length(D, order))
