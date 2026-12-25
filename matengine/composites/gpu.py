"""The toughness test of `simulator.py` on a GPU: many designs at once, a finished design is replaced by the next one immediately.

Needs CuPy. One kernel launch advances every active design by one time step. A thread block owns a tile of nodes, loads it with a
two-node margin into shared memory, computes element forces once per tile and applies the velocity smoothing there, so each step reads
and writes the global state once.
"""
import numpy as np

from .simulator import N, PIXEL, VOID, Material, specimen

TX, TY = 26, 27                                                     # nodes owned by a thread block

SOURCE = """
#define GX (TX + 4)
#define GY (TY + 4)
#define W (NX + 1)
#define H (NY + 1)
#define A 0.21132486540518713f
#define B 0.78867513459481287f

__device__ __forceinline__ void point(float a, float b, float c, float d, float m, float l, float& px, float& qx, float& py, float& qy, float& w)
{   // Neo-Hookean stress at a Gauss point; (px,qx) x-derivative part, (py,qy) y-derivative part
    float J = fmaxf(a * d - b * c, 0.05f), z = (J - 1.f) / (J + 1.f), q = z * z;
    float L = 2.f * z * (1.f + q * (1.f / 3 + q * (1.f / 5 + q * (1.f / 7)))), k = (l * L - m) / J;
    px += m * a + k * d; qx += m * c - k * b; py += m * b - k * c; qy += m * d + k * a;
    w = fmaxf(w, 0.5f * m * (a * a + b * b + c * c + d * d - 2.f) + L * (0.5f * l * L - m));
}

extern "C" __global__ void step(const float* __restrict__ u0, const float* __restrict__ v0, float* __restrict__ u1, float* __restrict__ v1,
                                unsigned char* __restrict__ mat, const int* __restrict__ slots, float* __restrict__ pull)
{
    __shared__ float ux[GY][GX], uy[GY][GX], fx[GY][GX], fy[GY][GX];
    const int slot = slots[blockIdx.z], gx = threadIdx.x, gy = threadIdx.y;
    const int x0 = blockIdx.x * TX - 2, y0 = blockIdx.y * TY - 2, x = x0 + gx, y = y0 + gy;
    const size_t n = (size_t)slot * 2 * H * W + (size_t)y * W + x, up = (size_t)H * W;
    const bool node = x >= 0 && x <= NX && y >= 0 && y <= NY;
    float ox = 0, oy = 0, vx = 0, vy = 0;
    if (node) { ox = u0[n]; oy = u0[n + up]; vx = v0[n]; vy = v0[n + up]; }
    ux[gy][gx] = ox; uy[gy][gx] = oy; fx[gy][gx] = 0; fy[gy][gx] = 0;
    __syncthreads();

    const bool element = gx < GX - 1 && gy < GY - 1 && x >= 0 && x < NX && y >= 0 && y < NY;
    float g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (element) {
        const size_t e = (size_t)slot * NY * NX + y * NX + x;
        const int k = mat[e];
        if (k != 3) {
            const float m = k == 0 ? MU0 : k == 1 ? MU1 : MU2, l = k == 0 ? LA0 : k == 1 ? LA1 : LA2, c = k == 0 ? CAP0 : k == 1 ? CAP1 : CAP2;
            float p = IH * (ux[gy][gx + 1] - ux[gy][gx]), q = IH * (ux[gy + 1][gx + 1] - ux[gy + 1][gx]);
            const float xx0 = 1.f + B * p + A * q, xx1 = 1.f + A * p + B * q;
            p = IH * (uy[gy][gx + 1] - uy[gy][gx]); q = IH * (uy[gy + 1][gx + 1] - uy[gy + 1][gx]);
            const float yx0 = B * p + A * q, yx1 = A * p + B * q;
            p = IH * (ux[gy + 1][gx] - ux[gy][gx]); q = IH * (ux[gy + 1][gx + 1] - ux[gy][gx + 1]);
            const float xy0 = B * p + A * q, xy1 = A * p + B * q;
            p = IH * (uy[gy + 1][gx] - uy[gy][gx]); q = IH * (uy[gy + 1][gx + 1] - uy[gy][gx + 1]);
            const float yy0 = 1.f + B * p + A * q, yy1 = 1.f + A * p + B * q;
            float a0 = 0, b0 = 0, a1 = 0, b1 = 0, c0 = 0, d0 = 0, c1 = 0, d1 = 0, w = -1e30f;
            point(xx0, xy0, yx0, yy0, m, l, a0, b0, c0, d0, w);
            point(xx0, xy1, yx0, yy1, m, l, a0, b0, c1, d1, w);
            point(xx1, xy0, yx1, yy0, m, l, a1, b1, c0, d0, w);
            point(xx1, xy1, yx1, yy1, m, l, a1, b1, c1, d1, w);
            if (w > c) {                                            // every tile that sees the element decides alike; its owner records it
                if (gx >= 2 && gx < TX + 2 && gy >= 2 && gy < TY + 2) mat[e] = 3;
            } else {
                float r = Q * (B * a0 + A * a1), s = Q * (A * a0 + B * a1), t = Q * (B * c0 + A * c1), o = Q * (A * c0 + B * c1);
                g[0] = r + t; g[1] = o - r; g[2] = s - t; g[3] = -s - o;
                r = Q * (B * b0 + A * b1); s = Q * (A * b0 + B * b1); t = Q * (B * d0 + A * d1); o = Q * (A * d0 + B * d1);
                g[4] = r + t; g[5] = o - r; g[6] = s - t; g[7] = -s - o;
            }
        }
    }
    if (element) { fx[gy][gx] += g[0]; fy[gy][gx] += g[4]; } __syncthreads();
    if (element) { fx[gy][gx + 1] += g[1]; fy[gy][gx + 1] += g[5]; } __syncthreads();
    if (element) { fx[gy + 1][gx] += g[2]; fy[gy + 1][gx] += g[6]; } __syncthreads();
    if (element) { fx[gy + 1][gx + 1] += g[3]; fy[gy + 1][gx + 1] += g[7]; } __syncthreads();

    const bool own = node && gx >= 2 && gx < TX + 2 && gy >= 2 && gy < TY + 2;
    if (own && gx == 2 && (y == 0 || y == NY)) {                    // reactions at the grips, one writer per tile
        float sum = 0;
        for (int i = 2; i < TX + 2 && x0 + i <= NX; i++) sum += fy[gy][i];
        pull[(slot * 2 + (y == NY)) * BX + blockIdx.x] += sum;
    }
    __syncthreads();
    if (node) {
        vx += K * fx[gy][gx]; vy += K * fy[gy][gx];
        if (y == 0) vy = 0;
        if (y == NY) vy = SPEED;
    }
    fx[gy][gx] = vx; fy[gy][gx] = vy;
    __syncthreads();
    if (own) {
        float sx = 0, sy = 0;
        for (int j = -1; j <= 1; j++)
            for (int i = -1; i <= 1; i++) {
                const int p = min(max(x + i, 0), NX) - x0, q = min(max(y + j, 0), NY) - y0;
                sx += fx[q][p]; sy += fy[q][p];
            }
        vx = KEEP * vx + NINTH * sx; vy = KEEP * vy + NINTH * sy;
        if (y == 0) vy = 0;
        if (y == NY) vy = SPEED;
        v1[n] = vx; v1[n + up] = vy; u1[n] = ox + DT * vx; u1[n + up] = oy + DT * vy;
    }
}
"""


class ToughnessTester:
    """Simulates designs in batches on one GPU. `run` returns toughness in J/m3; `submit`/`poll` allow a steady stream."""

    def __init__(self, material=Material(), slots=128, every=200, drop=0.2, device=0, build=specimen):
        import cupy
        if every % 2:
            raise ValueError("`every` must be even")                # the state must end up in the buffer new designs are written to
        self.cp, self.device, self.slots, self.every, self.drop, self.material = cupy, cupy.cuda.Device(device), slots, every, drop, material
        self.build = build                                          # pattern -> material map, rows along the pulling direction
        NY, NX = build(np.ones((N, N), np.uint8)).shape
        self.shape, BX = (NY, NX), -(-(NX + 1) // TX)
        self.blocks = BX, -(-(NY + 1) // TY)
        mu, lam = material.lame(material.modulus)
        h = PIXEL / 2
        speed = np.sqrt((lam[:3] + 2 * mu[:3]).max() / material.density)
        self.dt = min(material.courant * h / speed, 0.7 / material.damping)
        a = material.damping * self.dt
        f = lambda v: f"{float(np.float32(v)):.9e}f"
        flags = dict(NX=NX, NY=NY, TX=TX, TY=TY, BX=BX, IH=f(1 / h), Q=f(h / 4), K=f(self.dt / (material.density * h * h)), DT=f(self.dt),
                     KEEP=f(1 - a), NINTH=f(a / 9), SPEED=f(material.rate * NY * h), **{f"MU{i}": f(mu[i]) for i in range(3)},
                     **{f"LA{i}": f(lam[i]) for i in range(3)}, **{f"CAP{i}": f(material.strength[i]) for i in range(3)})
        self.width = NX * h
        with self.device:
            self.kernel = cupy.RawModule(code="\n".join(f"#define {k} {v}" for k, v in flags.items()) + SOURCE).get_function("step")
            shape = (slots, 2, NY + 1, NX + 1)
            self.u, self.v = [cupy.zeros(shape, "f4") for _ in range(2)], [cupy.zeros(shape, "f4") for _ in range(2)]
            self.mat, self.pull = cupy.full((slots, NY, NX), VOID, "u1"), cupy.zeros((slots, 2, BX), "f4")
            self.start = cupy.broadcast_to((cupy.arange(NY + 1, dtype="f4") * np.float32(material.rate * h))[:, None], (NY + 1, NX + 1)).copy()
        self.free, self.active, self.queue = list(range(slots)), {}, []
        self.work = 0                                               # element-steps simulated, for cost accounting

    def submit(self, tag, pattern):
        self.queue.append((tag, pattern))

    def poll(self):
        """Advance all active designs by one sampling interval; returns [(tag, toughness, strain at the end)] of finished designs."""
        cp, q = self.cp, self.every
        with self.device:
            if self.queue and self.free:
                take = min(len(self.queue), len(self.free))
                slots = [self.free.pop() for _ in range(take)]
                jobs, self.queue = self.queue[:take], self.queue[take:]
                where = cp.asarray(slots)
                self.mat[where] = cp.asarray(np.stack([self.build(p) for _, p in jobs]).astype(np.uint8))
                self.u[0][where], self.v[0][where], self.v[0][where, 1] = 0, 0, self.start
                for s, (tag, _) in zip(slots, jobs):
                    self.active[s] = [tag, 0, 0.0, 0.0, 0.0]        # tag, samples, area, peak, last stress
            if not self.active:
                return []
            ids = np.array(sorted(self.active), np.int32)
            index = cp.asarray(ids)
            self.pull.fill(0)
            for _ in range(q):
                self.kernel((*self.blocks, len(ids)), (TX + 4, TY + 4, 1), (self.u[0], self.v[0], self.u[1], self.v[1], self.mat, index, self.pull))
                self.u.reverse()
                self.v.reverse()
            r = cp.asnumpy(self.pull).astype(float).sum(2)
        self.work += q * len(ids) * self.shape[0] * self.shape[1]
        done, de = [], self.material.rate * self.dt * q
        for s in ids:
            job = self.active[s]
            stress = (r[s, 0] - r[s, 1]) / 2 / q / self.width
            job[1] += 1
            job[2] += (stress + job[4]) / 2 * de
            job[3] = max(job[3], stress)
            strain = job[1] * de
            if (stress < self.drop * job[3] and stress < job[4] and strain > 1e-3) or strain >= self.material.limit:
                done.append((job[0], job[2], strain))
                del self.active[s]
                self.free.append(int(s))
            else:
                job[4] = stress
        return done

    def run(self, patterns):
        for i, p in enumerate(patterns):
            self.submit(i, p)
        out = np.zeros(len(patterns))
        while self.queue or self.active:
            for i, t, _ in self.poll():
                out[i] = t
        return out
