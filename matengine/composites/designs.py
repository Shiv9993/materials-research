"""The microstructure design space of Li et al.: 20x20 binary patterns with p4m symmetry and a rigid fraction of 0.5-0.85.

A design is stored as 55 bits, one per symmetry orbit. `mutate` is the paper's mutation operator (Note S3.3).
"""
import numpy as np

N = 20
LOW, HIGH = 0.5, 0.85


def _orbits():
    i, j = np.indices((N, N))
    i, j = np.minimum(i, N - 1 - i), np.minimum(j, N - 1 - j)       # mirror to one quadrant
    i, j = np.minimum(i, j), np.maximum(i, j)                       # mirror along the diagonal
    code = i * N + j
    return np.unique(code, return_inverse=True)[1].reshape(N, N)


ORBIT = _orbits()                                                   # 20x20 -> orbit index 0..54
SIZE = np.bincount(ORBIT.ravel())                                   # pixels per orbit (4 or 8)
K = len(SIZE)
_c = np.arange(N) + 0.5
_near = np.unique(ORBIT[np.hypot(*np.meshgrid(_c, _c)) <= 4])       # orbits within four pixels of a corner
CORNER = ORBIT[0, 0]


def expand(bits):
    """(..., 55) bits -> (..., 20, 20) patterns."""
    return np.asarray(bits)[..., ORBIT]


def fraction(bits):
    return np.asarray(bits) @ SIZE / N ** 2


def valid(bits):
    """Rigid fraction in range, corner pixel rigid, and rigid corners (radius 4) once the fraction reaches 0.8."""
    b = np.asarray(bits)
    f = b @ SIZE / N ** 2
    return (f >= LOW - 1e-9) & (f <= HIGH + 1e-9) & (b[..., CORNER] == 1) & ((f < 0.8 - 1e-9) | b[..., _near].all(-1))


def random_designs(n, rng):
    """n distinct designs with rigid fractions spread evenly over the allowed range."""
    out, seen = [], set()
    while len(out) < n:
        p = rng.uniform(LOW, HIGH)
        b = (rng.random(K) < p).astype(np.uint8)
        b[CORNER] = 1
        if p >= 0.8:
            b[_near] = 1
        if valid(b) and b.tobytes() not in seen:
            seen.add(b.tobytes())
            out.append(b)
    return np.array(out)


def _change(p, rng):
    r = rng.random()
    if r < 0.86:                                                    # flip one pixel
        i, j = rng.integers(0, N, 2)
        p[ORBIT == ORBIT[i, j]] ^= 1
        return
    changed = np.zeros((N, N), bool)
    if r < 0.97:                                                    # a straight line of pixels gets one random value
        a, b = rng.integers(0, N, 2), rng.integers(0, N, 2)
        n = int(np.abs(b - a).max()) + 1
        i, j = (np.rint(np.linspace(a[k], b[k], n)).astype(int) for k in range(2))
        value = rng.integers(0, 2)
        changed[i, j] = True
    else:                                                           # a square gets the complement of its top-left pixel
        i, j = rng.integers(0, N, 2)
        s = rng.integers(1, N - max(i, j) + 1)
        value = 1 - p[i, j]
        changed[i:i + s, j:j + s] = True
    p[np.isin(ORBIT, ORBIT[changed])] = value                       # mirrored across the whole pattern


def mutate(bits, rng):
    """One mutation, repeated until the design is valid; designs that fall below half rigid are inverted, as in the paper."""
    p = expand(bits).astype(np.uint8)
    while True:
        _change(p, rng)
        if p.mean() < LOW:
            p ^= 1
            p[ORBIT == CORNER] = 1
        b = np.empty(K, np.uint8)
        b[ORBIT.ravel()] = p.ravel()
        if valid(b):
            return b
