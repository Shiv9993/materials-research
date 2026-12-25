"""Young's modulus of a microstructure by one exact linear solve (the paper relaxes an explicit solver for 10,000 steps instead).

The specimen is Li et al.'s: 1x2 tiles, 40x80 elements, pulled along the long side with the sides free. The stiffness matrix is block
tridiagonal over node rows: a GPU factorises a batch of designs row by row, a CPU uses a banded solver (8 ms per design and core).
"""
import numpy as np
import torch
from numba import njit, prange
from scipy.linalg import lapack

from .simulator import S, Material, upsample


def _element(lam, mu):
    """8x8 stiffness of a square bilinear element (2x2 Gauss points); node order (0,0), (1,0), (0,1), (1,1), dofs x then y."""
    k = np.zeros((8, 8))
    d = np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])
    for s in (0.5 - 0.5 / 3 ** 0.5, 0.5 + 0.5 / 3 ** 0.5):
        for t in (0.5 - 0.5 / 3 ** 0.5, 0.5 + 0.5 / 3 ** 0.5):
            dx = np.array([-(1 - t), 1 - t, -t, t])
            dy = np.array([-(1 - s), -s, 1 - s, s])
            b = np.zeros((3, 8))
            b[0, ::2], b[1, 1::2], b[2, ::2], b[2, 1::2] = dx, dy, dy, dx
            k += b.T @ d @ b / 4
    return k


@njit(cache=True)
def _assemble(m, ke, ny):
    """Lower band storage of the stiffness matrix, band[i - j, j]; both grips and one x displacement are prescribed."""
    nx = m.shape[1]
    w = 2 * (nx + 1)
    n, b = w * (ny + 1), w + 3
    band, rhs, dof = np.zeros((b + 1, n)), np.zeros(n), np.empty(8, np.int64)
    for j in range(ny):
        for i in range(nx):
            for a in range(4):
                dof[a], dof[a + 4] = j * w + 2 * i + a, (j + 1) * w + 2 * i + a
            k = ke[m[j % m.shape[0], i]]
            for a in range(8):
                for c in range(8):
                    if dof[a] >= dof[c]:
                        band[dof[a] - dof[c], dof[c]] += k[a, c]
    fixed = np.concatenate((np.arange(0, 1), np.arange(1, w, 2), ny * w + np.arange(1, w, 2)))
    value = (fixed > w).astype(np.float64)                          # the upper grip moves by one
    for d, v in zip(fixed, value):
        for r in range(1, b + 1):
            if d + r < n:
                rhs[d + r] -= band[r, d] * v
                band[r, d] = 0
            if d >= r:
                rhs[d - r] -= band[r, d - r] * v
                band[r, d - r] = 0
        band[0, d] = 1
    rhs[fixed] = value
    return band, rhs


@njit(cache=True, fastmath=True, error_model="numpy")
def _eighth(m, ke):
    """Reaction of an eighth of the specimen (half a tile by half a tile): mirror planes at the right, bottom and top, free at the left,
    top moved by one."""
    ny, nx = m.shape
    w = 2 * (nx + 1)
    n, b = w * (ny + 1), w + 3
    a, rhs, dof = np.zeros((n + b + 2, b + 1)), np.zeros(n + b + 2), np.empty(8, np.int64)      # a[i, b - i + j] holds entry (i, j), j <= i
    fixed, value = np.zeros(n, np.bool_), np.zeros(n)
    for i in range(nx + 1):
        fixed[2 * i + 1] = fixed[ny * w + 2 * i + 1] = True
        value[ny * w + 2 * i + 1] = 1
    for j in range(ny + 1):
        fixed[j * w + 2 * nx] = True
    top = 0.0
    for j in range(ny):
        for i in range(nx):
            for r in range(4):
                dof[r], dof[r + 4] = j * w + 2 * i + r, (j + 1) * w + 2 * i + r
            k = ke[m[j, i]]
            for r in range(8):
                p = dof[r]
                for c in range(8):
                    q = dof[c]
                    if fixed[p]:
                        if fixed[q]:
                            top += value[p] * k[r, c] * value[q]
                    elif fixed[q]:
                        rhs[p] -= k[r, c] * value[q]
                    elif p >= q:
                        a[p, b - p + q] += k[r, c]
    for i in range(n):
        if fixed[i]:
            a[i, b] = 1
    # Cholesky factorisation, two columns at a time. The forward solution y of the load is enough: reaction = top - y.y
    u, v, work = np.empty(b), np.empty(b), 0.0
    for p in range(0, n, 2):
        d1 = np.sqrt(a[p, b])
        side = a[p + 1, b - 1] / d1
        d2 = np.sqrt(a[p + 1, b] - side * side)
        y1 = rhs[p] / d1
        y2 = (rhs[p + 1] - side * y1) / d2
        work += y1 * y1 + y2 * y2
        for r in range(b):                                          # columns p and p + 1 of the factor, rows from p + 2
            row = a[p + 2 + r]
            u[r] = row[b - 2 - r] / d1 if r < b - 1 else 0.0
            v[r] = (row[b - 1 - r] - side * u[r]) / d2
        for r in range(b):
            f, g = u[r], v[r]
            if f != 0 or g != 0:
                row = a[p + 2 + r, b - r:]
                for c in range(r + 1):
                    row[c] -= f * u[c] + g * v[c]
                rhs[p + 2 + r] -= f * y1 + g * y2
    return top - work


@njit(parallel=True, cache=True)
def _eighths(maps, ke):
    out = np.empty(len(maps))
    for i in prange(len(maps)):
        out[i] = _eighth(maps[i], ke)
    return out


def _eighths_on(maps, ke, device):
    """The same as `_eighths` on another device: a batch of specimens at once, eliminated node row by node row."""
    maps, ke = torch.as_tensor(maps, device=device), torch.as_tensor(ke, device=device)
    n, ny, nx = maps.shape
    w = 2 * (nx + 1)
    dof = 2 * torch.arange(nx, device=device)[:, None] + torch.arange(4, device=device)
    index = (dof[:, :, None] * w + dof[:, None, :]).reshape(-1)

    def blocks(a, b):                                               # quarter (a, b) of the element matrices, assembled for every element row
        out = torch.zeros(n * ny, w * w, dtype=ke.dtype, device=device)
        return out.index_add_(1, index, ke[maps.reshape(n * ny, nx)][:, :, a:a + 4, b:b + 4].reshape(n * ny, -1)).view(n, ny, w, w)

    low, high, couple = blocks(0, 0), blocks(4, 4), blocks(0, 4)
    inner = torch.ones(w, dtype=ke.dtype, device=device)            # free unknowns of a node row: all but x at the right mirror plane,
    inner[2 * nx] = 0
    grip = inner.clone()                                            # and at the bottom and the top no y either
    grip[1::2] = 0
    free = [grip] + [inner] * (ny - 1) + [grip]
    eye, y = torch.eye(w, dtype=ke.dtype, device=device), torch.arange(1, w, 2, device=device)
    diag, load, work = low[:, 0], torch.zeros(n, w, 1, dtype=ke.dtype, device=device), 0.0
    for j in range(ny + 1):
        if j >= ny - 1:                                             # the top moves by one
            load = load - (couple[:, j] if j < ny else high[:, ny - 1])[:, :, y].sum(2, keepdim=True)
        lower = torch.linalg.cholesky(diag * free[j][:, None] * free[j] + eye * (1 - free[j]))
        right = load * free[j][:, None]
        if j < ny:
            right = torch.cat([right, couple[:, j] * free[j][:, None] * free[j + 1]], 2)
        z = torch.linalg.solve_triangular(lower, right, upper=False)
        work = work + (z[..., 0] ** 2).sum(1)
        if j < ny:
            diag = high[:, j] - z[..., 1:].mT @ z[..., 1:]
            load = -z[..., 1:].mT @ z[..., :1]
            if j + 1 < ny:
                diag = diag + low[:, j + 1]
    total = high[:, ny - 1][:, y][:, :, y].sum((1, 2))
    return (total - work).cpu().numpy()


def fast_modulus(patterns, material=Material(), device="cpu"):
    """Young's modulus within 1-2 % from an eighth of the specimen, 0.3 ms per design and core. It ignores that the interface layer sits
    on one side of each pixel only, which breaks the mirror symmetry a little."""
    mu, lam = material.lame(material.stiffness)
    scale = mu.max()
    ke = np.stack([_element(l / scale, m / scale) for l, m in zip(lam, mu)])
    half = S // 2
    maps = np.stack([upsample(p)[half:, :half] for p in np.asarray(patterns)]).astype(np.int64)
    return (_eighths(maps, ke) if str(device) == "cpu" else _eighths_on(maps, ke, device)) * scale


def _banded(pattern, ke, tiles):
    """Reaction for a unit displacement of the upper grip, which equals twice the strain energy."""
    m, ny = upsample(pattern).astype(np.int64), S * tiles
    band, rhs = _assemble(m, ke, ny)
    factor, failed = lapack.dpbtrf(band, lower=1, overwrite_ab=1)
    u, _ = lapack.dpbtrs(factor, rhs, lower=1)
    if failed:
        raise np.linalg.LinAlgError("stiffness matrix is not positive definite")
    u = u.reshape(ny + 1, S + 1, 2)
    q = np.stack([u[:-1, :-1], u[:-1, 1:], u[1:, :-1], u[1:, 1:]], 2).reshape(ny, S, 8)
    return np.einsum("jia,jiab,jib", q, ke[np.tile(m, (tiles, 1))], q)


def youngs_modulus(patterns, material=Material(), tiles=2, device="cpu", batch=256):
    """(n, 20, 20) patterns -> (n,) Young's moduli in Pa."""
    patterns = np.asarray(patterns)
    if patterns.ndim == 2:
        return float(youngs_modulus(patterns[None], material, tiles, device)[0])
    mu, lam = material.lame(material.stiffness)
    scale = mu.max()
    ke = np.stack([_element(l / scale, m / scale) for l, m in zip(lam, mu)])
    if str(device) == "cpu":
        return np.array([_banded(p, ke, tiles) for p in patterns]) * scale * tiles
    parts = [_batched(patterns[i:i + batch], torch.tensor(ke, device=device), tiles, device) for i in range(0, len(patterns), batch)]
    return np.concatenate(parts) * scale * tiles


def _batched(patterns, ke, tiles, device):
    """The same reaction for a batch of patterns by block elimination over the node rows."""
    maps = torch.tensor(np.stack([upsample(p) for p in patterns]).astype(np.int64), device=device)
    n, nx, ny = len(patterns), S, S * tiles
    w = 2 * (nx + 1)
    left = 2 * torch.arange(nx, device=device)[:, None]
    low, high = left + torch.arange(4, device=device), left + torch.arange(4, device=device)      # dofs of an element in one node row
    rows, cols = low[:, :, None].expand(nx, 4, 4), high[:, None, :].expand(nx, 4, 4)
    index = (rows * w + cols).reshape(-1)

    def block(e, a, b):                                             # assemble one quarter of the element matrices into a w x w block
        out = torch.zeros(n, w * w, dtype=torch.float64, device=device)
        return out.index_add_(1, index, e[:, :, a:a + 4, b:b + 4].reshape(n, -1)).view(n, w, w)

    layers = [ke[maps[:, j % S]] for j in range(ny)]                # (n, nx, 8, 8) per element row
    # Unknowns: all x displacements except one pin, and the y displacements of the inner rows; grips prescribe y.
    x, y = torch.arange(0, w, 2, device=device), torch.arange(1, w, 2, device=device)
    pull = torch.zeros(n, w, 1, dtype=torch.float64, device=device)
    pull[:, y] = 1                                                  # unit displacement of the upper grip
    # First row: y fixed at 0, x free but for node 0.
    diag, rhs = block(layers[0], 0, 0), torch.zeros(n, w, 1, dtype=torch.float64, device=device)
    fixed = torch.cat([y, x[:1]])
    diag[:, fixed] = 0
    diag[:, :, fixed] = 0
    diag[:, fixed, fixed] = 1
    couple = block(layers[0], 0, 4)
    couple[:, fixed] = 0
    for j in range(1, ny + 1):
        lower = torch.linalg.cholesky(diag)
        z = torch.linalg.solve_triangular(lower, torch.cat([couple, rhs], 2), upper=False)
        zc, zr = z[..., :w], z[..., w:]
        diag = block(layers[j - 1], 4, 4) - zc.mT @ zc
        rhs = -zc.mT @ zr
        if j < ny:
            diag = diag + block(layers[j], 0, 0)
            couple = block(layers[j], 0, 4)
        diag = (diag + diag.mT) / 2
    # Last row: y displacement 1, x free. The reaction is the y-force on the upper grip.
    lower = torch.linalg.cholesky(diag[:, x][:, :, x])
    a = torch.linalg.solve_triangular(lower, rhs[:, x] - diag[:, x][:, :, y].sum(2, keepdim=True), upper=False)
    a = torch.linalg.solve_triangular(lower.mT, a, upper=True)
    force = (diag[:, y][:, :, x] @ a).sum((1, 2)) + diag[:, y][:, :, y].sum((1, 2)) - rhs[:, y].sum((1, 2))
    return force.cpu().numpy()
