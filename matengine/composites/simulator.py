"""Tensile testing of two-material microstructures: a re-implementation of the simulator in Li et al. (Science Advances 2024).

The authors describe it in Note S3 of arXiv:2302.01078 but published no code, so this follows the text:

* a design is a 20x20 pattern (1 rigid, 0 soft), upsampled two times with a third "interface" material between unlike pixels;
* stiffness: 2x1 tiles stretched by 1e-4. They relax an explicit solver to equilibrium; here the linear system is solved directly;
* toughness: 5x4 tiles with a notch, Neo-Hookean elements with four Gauss points, explicit time integration, velocity smoothing for
  viscosity, elements deleted above a material-specific strain-energy density; toughness is the area under the stress-strain curve.

The fitted material constants are not in the paper. `Material` holds values inside its published ranges (Tables S9, S10) that reproduce
the three base-material measurements it fits first (Table S2).
"""
from dataclasses import dataclass, field

import numpy as np
from numba import njit

N = 20                                                              # pixels per side of a pattern
S = 2 * N                                                           # finite elements per side of a pattern
PIXEL = 260e-6                                                      # metres
SOFT, RIGID, INTERFACE, VOID = 0, 1, 2, 3


@dataclass(frozen=True)
class Material:
    """Constants in SI units, in the order soft, rigid, interface."""
    stiffness: tuple = (1.0091e6, 2.6613e9, 0.5642e9)               # Young's modulus seen by the stiffness test
    modulus: tuple = (1.0e6, 1.0e9, 0.212e9)                        # Young's modulus seen by the toughness test
    poisson: tuple = (0.45, 0.3, 0.35)
    strength: tuple = (1e5, 6.16e6, 8.1e7)                          # strain-energy density at which an element fails, J/m3
    damping: float = 1e6                                            # 1/s
    density: float = 1180.0                                         # kg/m3
    rate: float = 20.0                                              # strain per second
    courant: float = 0.742                                          # gives the paper's time step of 1e-7 s
    limit: float = 0.3                                              # largest strain simulated

    def lame(self, moduli):
        e, n = np.array(moduli), np.array(self.poisson)
        n2, e2 = n / (1 + n), e * (1 + 2 * n) / (1 + n) ** 2        # plane stress expressed through plane-strain formulas
        return np.append(e2 / (2 * (1 + n2)), 0), np.append(e2 * n2 / ((1 + n2) * (1 - 2 * n2)), 0)


def upsample(pattern):
    """20x20 pattern -> 40x40 material map. Elements sitting on a pixel boundary become interface if the pixels differ."""
    p = np.asarray(pattern, dtype=np.int8)
    right, up = np.roll(p, -1, 1), np.roll(p, -1, 0)
    corner = np.roll(up, -1, 1)
    out = np.empty((S, S), np.int8)
    out[::2, ::2] = p
    out[::2, 1::2] = np.where(p == right, p, INTERFACE)
    out[1::2, ::2] = np.where(p == up, p, INTERFACE)
    out[1::2, 1::2] = np.where((p == right) & (p == up) & (p == corner), p, INTERFACE)
    return out


def specimen(pattern, tiles=(4, 5), notch=True):
    """Material map of the notched toughness specimen, rows along the pulling direction (Fig. S5A)."""
    m = np.tile(upsample(pattern) if np.ndim(pattern) == 2 else np.full((S, S), pattern, np.int8), tiles)
    if notch:
        row = m.shape[0] // 2                                       # the slit is the element row just above mid-height
        m[row, :S] = VOID
        for x in range(26):                                         # triangular cut: seven steps, 8 elements high at the edge
            k = 7 - int(x / 26 * 7)
            m[row - k:row + 1 + k, x] = VOID
    return m


WIDTH = 256                                                         # work-array width; fixed so that the compiler can vectorise


def half_specimen(pattern, rows=20, cols=80, notch=40):
    """A miniature of the notched specimen: the upper half only, held at its symmetry plane, `rows` high and `cols` wide."""
    m = np.roll(upsample(pattern), 1, 0)                            # the first row lies on the mirror plane between two tiles
    m = np.tile(m, (-(-rows // S), -(-cols // S)))[:rows, :cols].copy()
    m[0, :notch] = VOID
    return m


@njit(fastmath=True, error_model="numpy", inline="always")
def _gauss_point(B, n, xx, xy, yx, yy, px, py, first):
    """Neo-Hookean stress at one Gauss point of n elements: x-derivative part added to rows px, y-derivative part to rows py."""
    one, half, two = np.float32(1), np.float32(0.5), np.float32(2)
    third, fifth, seventh, floor = np.float32(1 / 3), np.float32(1 / 5), np.float32(1 / 7), np.float32(0.05)
    for i in range(n):
        a, b, c, d, m, l = B[xx, i], B[xy, i], B[yx, i], B[yy, i], B[12, i], B[13, i]
        J = max(a * d - b * c, floor)                               # crushed elements are far above any failure threshold
        z = (J - one) / (J + one)
        q = z * z
        log = two * z * (one + q * (third + q * (fifth + q * seventh)))          # ln J, error < 1e-6 for 0.6 < J < 1.7
        k = (l * log - m) / J
        B[px, i] += m * a + k * d
        B[px + 1, i] += m * c - k * b
        B[py, i] += m * b - k * c
        B[py + 1, i] += m * d + k * a
        e = half * m * (a * a + b * b + c * c + d * d - two) + log * (half * l * log - m)
        B[14, i] = e if first else max(B[14, i], e)


@njit(fastmath=True, error_model="numpy", cache=True)
def _forces(u, mu, lam, dead, cap, f, h):
    """Nodal forces of all elements; elements whose energy density exceeds `cap` are deleted. Returns the number deleted."""
    ny, nx = mu.shape
    B = np.empty((28, WIDTH), np.float32)
    a, b = np.float32(0.5 - 0.5 / np.sqrt(3.0)), np.float32(0.5 + 0.5 / np.sqrt(3.0))
    ih, s, one = np.float32(1 / h), np.float32(h / 4), np.float32(1)
    f[:] = 0
    killed = 0
    for j in range(ny):
        for d in range(2):
            lower, upper = u[d, j], u[d, j + 1]
            for i in range(nx + 1):
                B[4 * d, i] = lower[i]
                B[4 * d + 1, i] = upper[i]
        m, l, c = mu[j], lam[j], cap[j]
        for i in range(nx):
            B[12, i] = m[i]
            B[13, i] = l[i]
        for i in range(nx):                                         # displacement gradients: rows 16-19 along x, 20-23 along y
            p, q = ih * (B[0, i + 1] - B[0, i]), ih * (B[1, i + 1] - B[1, i])
            B[16, i], B[17, i] = one + b * p + a * q, one + a * p + b * q
        for i in range(nx):
            p, q = ih * (B[4, i + 1] - B[4, i]), ih * (B[5, i + 1] - B[5, i])
            B[18, i], B[19, i] = b * p + a * q, a * p + b * q
        for i in range(nx):
            p, q = ih * (B[1, i] - B[0, i]), ih * (B[1, i + 1] - B[0, i + 1])
            B[20, i], B[21, i] = b * p + a * q, a * p + b * q
        for i in range(nx):
            p, q = ih * (B[5, i] - B[4, i]), ih * (B[5, i + 1] - B[4, i + 1])
            B[22, i], B[23, i] = one + b * p + a * q, one + a * p + b * q
        for k in (0, 1, 2, 3, 6, 7, 8, 9):
            for i in range(nx):
                B[k, i] = 0
        _gauss_point(B, nx, 16, 20, 18, 22, 0, 6, True)             # (left, lower)
        _gauss_point(B, nx, 16, 21, 18, 23, 0, 8, False)            # (right, lower)
        _gauss_point(B, nx, 17, 20, 19, 22, 2, 6, False)            # (left, upper)
        _gauss_point(B, nx, 17, 21, 19, 23, 2, 8, False)            # (right, upper)
        worst = np.float32(-1)
        for i in range(nx):
            worst = max(worst, B[14, i] - c[i])
        if worst > 0:
            for i in range(nx):
                if B[14, i] > c[i]:
                    m[i] = l[i] = 0
                    c[i] = np.float32(1e30)
                    dead[j, i] = 1
                    killed += 1
                    for k in (0, 1, 2, 3, 6, 7, 8, 9):
                        B[k, i] = 0
        for d in range(2):
            for i in range(nx):
                la, lb = s * (b * B[d, i] + a * B[2 + d, i]), s * (a * B[d, i] + b * B[2 + d, i])
                ma, mb = s * (b * B[6 + d, i] + a * B[8 + d, i]), s * (a * B[6 + d, i] + b * B[8 + d, i])
                B[24, i], B[25, i], B[26, i], B[27, i] = la + ma, mb - la, lb - ma, -lb - mb
            lower, upper = f[d, j], f[d, j + 1]
            for i in range(nx):
                lower[i] += B[24, i]
                upper[i] += B[26, i]
            for i in range(nx):
                lower[i + 1] += B[25, i]
                upper[i + 1] += B[27, i]
    return killed


@njit(fastmath=True, error_model="numpy", cache=True)
def _stretch(mu, lam, cap, h, dt, mass, rate, smooth, limit, drop, every):
    """Pull until the stress falls below `drop` times its peak. Returns strain and stress samples, deleted elements and steps."""
    ny, nx = mu.shape
    u, v, f = np.zeros((2, ny + 1, nx + 1), np.float32), np.zeros((2, ny + 1, nx + 1), np.float32), np.zeros((2, ny + 1, nx + 1), np.float32)
    dead = np.zeros((ny, nx), np.uint8)
    speed = rate * ny * h
    for j in range(ny + 1):
        v[1, j] = speed * j / ny                                    # start with a uniform strain rate instead of a shock
    k, keep, ninth, step = np.float32(dt / mass), np.float32(1 - smooth), np.float32(smooth / 9), np.float32(dt)
    total = int(limit / (rate * dt))
    strain, stress = np.zeros(total // every + 2), np.zeros(total // every + 2)
    w = np.empty((3, nx + 3), np.float32)
    n, peak, acc, t = 0, 0.0, 0.0, 0
    for t in range(1, total + 1):
        _forces(u, mu, lam, dead, cap, f, h)
        pull = 0.0
        for i in range(nx + 1):
            pull += 0.5 * (f[1, 0, i] - f[1, ny, i])                # mean of the reactions at both grips
        acc += pull / (nx * h)
        for d in range(2):
            vd, fd, ud = v[d], f[d], u[d]
            for j in range(ny + 1):
                a, b = vd[j], fd[j]
                for i in range(nx + 1):
                    a[i] += k * b[i]
            if d == 1:
                vd[0] = 0
                vd[ny] = np.float32(speed)
            for j in range(ny + 1):                                 # 3x3 mean, edges use the nearest node
                r, q = w[j % 3], vd[j]
                for i in range(1, nx):
                    r[i] = q[i - 1] + q[i] + q[i + 1]
                r[0], r[nx] = 2 * q[0] + q[1], q[nx - 1] + 2 * q[nx]
                if j == 0:
                    w[2, :] = w[0, :]
                else:
                    r0, r1, r2, q = w[(j - 2) % 3], w[(j - 1) % 3], w[j % 3], vd[j - 1]
                    for i in range(nx + 1):
                        q[i] = keep * q[i] + ninth * (r0[i] + r1[i] + r2[i])
            r0, r1, q = w[(ny - 1) % 3], w[ny % 3], vd[ny]
            for i in range(nx + 1):
                q[i] = keep * q[i] + ninth * (r0[i] + 2 * r1[i])
            if d == 1:
                vd[0] = 0
                vd[ny] = np.float32(speed)
            for j in range(ny + 1):
                a, b = ud[j], vd[j]
                for i in range(nx + 1):
                    a[i] += step * b[i]
        if t % every == 0:
            n += 1
            strain[n], stress[n] = rate * dt * t, acc / every
            acc = 0.0
            peak = max(peak, stress[n])
            if stress[n] < drop * peak and stress[n] < stress[n - 1] and strain[n] > 1e-3:
                break
    return strain[:n + 1], stress[:n + 1], dead, t


def tensile_test(m, material=Material(), every=100, drop=0.2):
    """Stress-strain curve of a specimen given as a material map; returns (toughness, strain, stress, broken elements, steps)."""
    mu, lam = (x.astype(np.float32) for x in material.lame(material.modulus))
    cap = np.append(np.array(material.strength), 1e30).astype(np.float32)
    h = PIXEL / 2
    present = [k for k in range(3) if (m == k).any()]
    speed = max(np.sqrt((lam[k] + 2 * mu[k]) / material.density) for k in present)
    dt = min(material.courant * h / speed, 0.7 / material.damping)  # the smoothing is only stable for damping * dt < 0.75
    strain, stress, dead, steps = _stretch(mu[m], lam[m], cap[m], h, dt, material.density * h * h, material.rate, material.damping * dt,
                                           material.limit, drop, every)
    return float(np.sum((stress[1:] + stress[:-1]) / 2 * np.diff(strain))), strain, stress, dead, steps
