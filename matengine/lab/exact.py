"""Proof of optimality for `route.plan`: the shortest open path from a fixed start by linear programming and branch and bound.

Subtour constraints are added by minimum cuts until the linear programme is satisfied by a fractional tour; edges whose reduced cost
rules them out of any path shorter than the one supplied are dropped; HiGHS solves what is left to integrality.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow


def _violated(n, I, J, x):
    """Node sets crossed by fewer than two units of the fractional solution x."""
    g = sp.coo_matrix((np.where(x < 1e-9, 0, x), (I, J)), (n, n)).tocsr()
    g.eliminate_zeros()
    k, label = connected_components(g, False)
    if k > 1:
        return [label == c for c in range(k)]
    unit = 1_000_000
    capacity = sp.coo_matrix((np.rint(np.r_[x, x] * unit).astype(np.int32), (np.r_[I, J], np.r_[J, I])), (n, n)).tocsr()
    capacity.eliminate_zeros()
    out = {}
    for t in range(1, n):
        flow = maximum_flow(capacity, 0, t, method="dinic")
        if flow.flow_value < (2 - 1e-4) * unit:
            left = capacity - flow.flow
            left.data = (left.data > 0).astype(np.int32)
            left.eliminate_zeros()
            side = np.zeros(n, bool)
            side[breadth_first_order(left, 0, directed=True, return_predecessors=False)] = True
            out[side.tobytes()] = side
            if len(out) >= 12:
                break
    return list(out.values())


def optimum(D, upper, start=0, tolerance=1e-7):
    """Length of the shortest open path from `start`. `upper` is the length of any known path; a shorter one is found if it exists."""
    n = len(D) + 1                                                  # node 0 is a dummy joining the end to the start
    C = np.zeros((n, n))
    C[1:, 1:] = D
    I, J = np.triu_indices(n, 1)
    cost, m, dummy = C[I, J], len(I), I == 0
    low = (dummy & (J == start + 1)).astype(float)
    degree = sp.coo_matrix((np.ones(2 * m), (np.r_[I, J], np.r_[np.arange(m), np.arange(m)])), (n, m)).tocsr()
    active = dummy.copy()
    near = np.argsort(C[1:, 1:] + np.eye(n - 1) * 1e9, 1)[:, :10] + 1
    for i in range(1, n):
        active |= np.isin(I * n + J, np.minimum(i, near[i - 1]) * n + np.maximum(i, near[i - 1]))
    sets = []
    rows = lambda e: sp.csr_matrix(np.array([(s[I[e]] != s[J[e]]).astype(float) for s in sets]))
    while True:                                                     # linear programme over the active edges, pricing in the others
        e = np.flatnonzero(active)
        r = linprog(cost[e], A_ub=-rows(e) if sets else None, b_ub=np.full(len(sets), -2.0) if sets else None, A_eq=degree[:, e],
                    b_eq=np.full(n, 2.0), bounds=np.c_[low[e], np.ones(len(e))], method="highs")
        if r.status != 0:
            raise RuntimeError(r.message)
        new = _violated(n, I[e], J[e], r.x)
        if new:
            sets += new
            continue
        reduced = cost - r.eqlin.marginals[I] - r.eqlin.marginals[J] + (rows(np.arange(m)).T @ r.ineqlin.marginals if sets else 0)
        missing = ~active & (reduced < -1e-9)
        if not missing.any():
            break
        active |= missing
    gap = upper - r.fun
    if gap < tolerance * max(1, upper):
        return float(r.fun)
    keep = (reduced <= gap + 1e-7) | (low > 0)                      # an edge with a larger reduced cost is in no path shorter than `upper`
    keep[e] |= r.x > 1e-9
    k = np.flatnonzero(keep)
    while True:
        rules = [LinearConstraint(degree[:, k], 2, 2)] + ([LinearConstraint(rows(k), 2, np.inf)] if sets else [])
        z = milp(cost[k], constraints=rules, integrality=np.ones(len(k)), bounds=Bounds(low[k], 1), options={"mip_rel_gap": 1e-9})
        if z.status != 0:
            raise RuntimeError(z.message)
        g = sp.coo_matrix((np.round(z.x), (I[k], J[k])), (n, n)).tocsr()
        g.eliminate_zeros()
        parts, label = connected_components(g, False)
        if parts == 1:
            return float(z.fun)
        sets += [label == c for c in range(parts)]
