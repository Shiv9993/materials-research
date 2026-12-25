"""Where to touch a drop-cast film with a line-contact probe.

Siemenn et al. (arXiv:2411.09892) train a 921-million-parameter network to propose contact poses and throw away the invalid ones. Here
the feasible poses are computed: the distance transform of the film mask gives the exact clearance of every pose, so every pose returned
lies inside the film. Among the feasible poses, k are chosen that cover the film and differ in yaw. Nothing is trained.
"""
import math

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt


@njit(cache=True, fastmath=True)
def _clearance(edge, yaw, half, step):
    """Smallest distance to the background along the probe (pixels) for each yaw and each centre on a grid of `step` pixels."""
    H, W = edge.shape
    ny, nx, m = (H + step - 1) // step, (W + step - 1) // step, int(math.ceil(2 * half))
    out = np.zeros((len(yaw), ny, nx), np.float32)
    for a in range(len(yaw)):
        dx, dy = math.cos(yaw[a]) * half, -math.sin(yaw[a]) * half
        for iy in range(ny):
            for ix in range(nx):
                y, x = iy * step, ix * step
                v = edge[y, x]
                if v <= 0:
                    continue
                for k in range(m + 1):
                    t = 2.0 * k / m - 1
                    yy, xx = int(round(y + t * dy)), int(round(x + t * dx))
                    if yy < 0 or yy >= H or xx < 0 or xx >= W:
                        v = 0.0
                        break
                    v = min(v, edge[yy, xx])
                    if v <= 0:
                        break
                out[a, iy, ix] = v
    return out


@njit(cache=True, fastmath=True)
def _segment_distance(p, q):
    """Distance between two segments (x0, y0, x1, y1), zero if they cross."""
    side = lambda a, b, c, d, e, f: (c - a) * (f - b) - (d - b) * (e - a)
    if (side(p[0], p[1], p[2], p[3], q[0], q[1]) * side(p[0], p[1], p[2], p[3], q[2], q[3]) < 0
            and side(q[0], q[1], q[2], q[3], p[0], p[1]) * side(q[0], q[1], q[2], q[3], p[2], p[3]) < 0):
        return 0.0
    best = 1e30
    for s, t in ((p, q), (q, p)):
        for j in (0, 2):
            vx, vy = t[2] - t[0], t[3] - t[1]
            u = min(1.0, max(0.0, ((s[j] - t[0]) * vx + (s[j + 1] - t[1]) * vy) / (vx * vx + vy * vy)))
            best = min(best, (s[j] - t[0] - u * vx) ** 2 + (s[j + 1] - t[1] - u * vy) ** 2)
    return math.sqrt(best)


@njit(cache=True, fastmath=True)
def _covers(segments, points, radius):
    """Which film points lie within `radius` of each contact line."""
    out = np.zeros((len(segments), len(points)), np.bool_)
    for i in range(len(segments)):
        x0, y0, x1, y1 = segments[i]
        vx, vy = x1 - x0, y1 - y0
        for j in range(len(points)):
            u = min(1.0, max(0.0, ((points[j, 0] - x0) * vx + (points[j, 1] - y0) * vy) / (vx * vx + vy * vy)))
            out[i, j] = (points[j, 0] - x0 - u * vx) ** 2 + (points[j, 1] - y0 - u * vy) ** 2 <= radius * radius
    return out


@njit(cache=True, fastmath=True)
def _choose(segments, yaw, covers, k, gap, yaw_weight, starts):
    """k contacts at least `gap` apart that maximise covered area plus weighted yaw spread: greedy, then exchange, several starts."""
    n, m = covers.shape
    best, chosen = -1.0, np.full(k, -1)
    apart = np.zeros((n, n), np.bool_)
    for i in range(n):
        for j in range(i):
            apart[i, j] = apart[j, i] = _segment_distance(segments[i], segments[j]) >= gap
    for first in starts:
        c, count, value = np.full(k, -1), np.zeros(m, np.int64), 0.0
        c[0] = first
        count += covers[first]
        for sweep in range(12):
            changed = False
            for s in range(k):
                if sweep == 0 and s == 0:
                    continue
                old = c[s]
                if old >= 0:
                    count -= covers[old]
                pick, top = -1, -1.0
                for j in range(n):
                    good = True
                    for q in range(k):
                        if q != s and c[q] >= 0 and not apart[j, c[q]]:
                            good = False
                            break
                    if not good:
                        continue
                    area = 0
                    for t in range(m):
                        area += (count[t] > 0) or covers[j, t]
                    mean, e = yaw[j], 1
                    for q in range(k):
                        if q != s and c[q] >= 0:
                            mean += yaw[c[q]]
                            e += 1
                    mean /= e
                    var = (yaw[j] - mean) ** 2
                    for q in range(k):
                        if q != s and c[q] >= 0:
                            var += (yaw[c[q]] - mean) ** 2
                    x = area / m + yaw_weight * math.sqrt(var / e)
                    if x > top + 1e-9:
                        top, pick = x, j
                if pick < 0:
                    c[s] = -1
                    break
                c[s] = pick
                count += covers[pick]
                changed |= pick != old
                value = top
            if not changed or c.min() < 0:
                break
        if c.min() >= 0 and value > best:
            best = value
            chosen[:] = c
    return chosen


def contact_poses(mask, mm_per_px, k=3, probe_mm=4.5, max_yaw=44.0, margin_mm=0.4, gap_mm=0.4, sense_mm=0.6, yaw_weight=0.3, step=3,
                  yaws=9, candidates=260, seed=0):
    """Contact poses for a line probe on one film.

    mask: boolean image, True on the film. Returns (poses, clearance_mm): one row (x_px, y_px, yaw_deg) per contact and its distance to
    the film edge. Every pose is inside the film, with `margin_mm` to spare if the film allows it. Fewer than k rows if the film cannot
    hold k contacts `gap_mm` apart, none if the probe does not fit at all.
    """
    mask = np.asarray(mask, bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a two-dimensional image")
    edge = np.maximum(distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1].astype(np.float32) - 0.5, 0)
    half, yaw = probe_mm / mm_per_px / 2, np.radians(np.linspace(0, max_yaw, yaws))
    free = _clearance(edge, yaw, half, step)
    ys, xs = np.nonzero(mask[::4, ::4])
    points = np.c_[xs, ys] * 4.0
    rng = np.random.default_rng(seed)
    for margin in (margin_mm, margin_mm / 2, margin_mm / 4, 0.0):   # accept less clearance only if the film is too small for more
        a, y, x = np.nonzero(free > max(margin / mm_per_px, 1e-6))
        if not len(a):
            continue
        if len(a) > candidates:
            j = rng.choice(len(a), candidates, replace=False)
            a, y, x = a[j], y[j], x[j]
        X, Y = x * float(step), y * float(step)
        dx, dy = np.cos(yaw[a]) * half, -np.sin(yaw[a]) * half
        segments = np.c_[X - dx, Y - dy, X + dx, Y + dy]
        starts = np.argsort(np.hypot(X - X.mean(), Y - Y.mean()))[np.linspace(0, len(X) - 1, min(6, len(X))).astype(int)]
        for n in range(k, 0, -1):
            if n < k and margin > 0:
                break
            c = _choose(segments, yaw[a] / math.radians(max_yaw), _covers(segments, points, sense_mm / mm_per_px), n, gap_mm / mm_per_px,
                        yaw_weight, starts)
            if c[0] >= 0:
                return np.c_[X[c], Y[c], np.degrees(yaw[a[c]])], free[a[c], y[c], x[c]] * mm_per_px
    return np.zeros((0, 3)), np.zeros(0)


def touched_pixels(pose, probe_px):
    """Rows and columns under the probe, drawn exactly as in the authors' code (PV-Lab/SDCNN, utils.createContacts)."""
    r = np.radians(-pose[2])
    dx, dy = probe_px / 2 * np.cos(r), probe_px / 2 * np.sin(r)
    a = np.array([pose[0] - dx, pose[0] + dx]).round().astype(int)
    b = np.array([pose[1] - dy, pose[1] + dy]).round().astype(int)
    cols = np.arange(a[0], a[1])
    return np.linspace(b[0], b[1], len(cols)).round().astype(int), cols


def is_valid(mask, pose, probe_px):
    """The authors' success criterion: every pixel under the probe lies on the film."""
    r, c = touched_pixels(pose, probe_px)
    return bool((r >= 0).all() and (c >= 0).all() and (r < mask.shape[0]).all() and (c < mask.shape[1]).all() and mask[r, c].all())
