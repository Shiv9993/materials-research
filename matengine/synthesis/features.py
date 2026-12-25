"""What the model sees: how a published system relates to the material being asked about.

A *system* is one (zeolite, OSDA) pair with all its published recipes. Nothing here depends on the
recipes of the material being asked about; during training a system is hidden from itself.
"""
import numpy as np
import torch

# similarity kernels used to summarise the evidence around a query, and their widths
WIDTH = dict(soap=0.05, z_descriptor=0.35, o_descriptor=0.25, tanimoto=0.15, binding=0.1)


class SystemTables:
    """Training systems with the mean distance between the recipe sets of every two of them."""

    def __init__(self, recipes, rows, block=1500):
        self.rows = np.asarray(rows)
        self.pairs, self.of_row = recipes.systems(self.rows)
        self.n = np.bincount(self.of_row).astype(np.float32)
        self.docs = np.array([len(np.unique(recipes.doi[self.rows[self.of_row == i]])) for i in range(len(self.n))])
        q = torch.tensor(recipes.quantile[self.rows], dtype=torch.float32)
        x = torch.tensor(recipes.scaled[self.rows], dtype=torch.float32)
        owner, n = torch.tensor(self.of_row), torch.tensor(self.n)

        def between(distance, a):
            out = torch.zeros(len(n), len(n))
            for i in range(0, len(a), block):
                d = distance(a[i:i + block], a)
                out.index_add_(0, owner[i:i + block], torch.zeros(len(d), len(n)).index_add_(1, owner, d))
            return out / (n[:, None] * n[None])

        self.rank = between(lambda a, b: torch.cdist(a, b, p=1) / 12, q)       # all 12 parameters count equally
        self.euclid = between(torch.cdist, x)                                  # the geometry of DiffSyn's metric
        self.square = between(lambda a, b: 0.5 * torch.cdist(a, b) ** 2, x)

    def __len__(self):
        return len(self.n)


def pair_features(st, tables, query, hidden=None):
    """Features of every (query, training system) pair -> float32 tensor (Q, S, F).

    query:  (Q, 2) zeolite and OSDA indices
    hidden: (Q, S) mask of systems whose recipes must not influence the features of that query
    """
    qz, qo = np.asarray(query).T
    sz, so = tables.pairs.T
    rows = lambda m, a, b: m[np.ix_(a, b)].astype(np.float32)
    zz, oo = (lambda m: rows(m, qz, sz)), (lambda m: rows(m, qo, so))
    ones = np.ones((len(qz), 1), np.float32)
    hidden = np.zeros((len(qz), len(sz)), bool) if hidden is None else hidden

    same_z, same_o = qz[:, None] == sz[None], qo[:, None] == so[None]
    free_q, free_s = st.is_free[qo][:, None], st.is_free[so][None]
    soap, soap_known = zz(st.z_soap), zz(st.z_soap_known)
    z_desc, o_desc, tanimoto = zz(st.z_descriptor), oo(st.o_descriptor), oo(st.o_tanimoto)
    z_bind, z_bind_known = zz(st.z_binding), zz(st.z_binding_known)
    o_bind, o_bind_known = oo(st.o_binding), oo(st.o_binding_known)
    f = [same_z, same_o, free_q & free_s, free_q ^ free_s, ones * st.is_dense[sz][None],
         z_desc, o_desc, soap, 1 - soap_known, zz(st.z_graph), zz(st.z_amd), tanimoto, oo(st.o_charge), oo(st.o_volume),
         z_bind, o_bind, 1 - o_bind_known,
         ones * np.log(tables.n)[None] / 3, ones * np.log(tables.docs)[None]]

    kernels = [same_z, same_o,
               np.exp(-soap / WIDTH["soap"]) * soap_known,
               np.exp(-z_desc / WIDTH["z_descriptor"]),
               np.exp(-o_desc / WIDTH["o_descriptor"]) * (free_q == free_s),
               np.exp((tanimoto - 1) / WIDTH["tanimoto"]),
               np.exp((np.where(z_bind_known > 0, z_bind, -1) - 1) / WIDTH["binding"]),
               np.exp((np.where(o_bind_known > 0, o_bind, -1) - 1) / WIDTH["binding"])]
    kernels = [torch.from_numpy(np.where(hidden, 0, k).astype(np.float32)) for k in kernels]
    totals = [k.sum(1, keepdim=True) for k in kernels]
    f = [torch.from_numpy(np.asarray(x, np.float32)) for x in f]
    ones = torch.from_numpy(ones)

    # distance of each candidate's recipes to the kernel-weighted evidence: does this system agree with its peers?
    for m in (tables.rank, tables.square):
        typical = m.mean(0, keepdim=True)
        unit = typical.mean()
        f += [ones * typical / unit, ones * m.diagonal()[None] / unit]
        for k, t in zip(kernels, totals):
            d = torch.where(t > 1e-6, (k / t.clamp(min=1e-9)) @ m, typical)
            f += [d / unit, (d - d.min(1, keepdim=True).values) / unit]
    f += [torch.log1p(t).expand(-1, len(sz)) / 3 for t in totals]
    return torch.stack(f, -1)


def training_features(st, tables, hide_share=0.35, seed=0):
    """Every training system asked about itself without seeing itself, plus copies in which all evidence on the
    same zeolite, or on the same OSDA, is hidden too. The copies teach the model to handle unseen materials.

    returns features, hidden masks, the system each row stands for, and whether the row is a copy
    """
    rng = np.random.default_rng(seed)
    z, o = tables.pairs.T
    n, target = len(z), ~st.is_dense[z]
    itself = np.eye(n, dtype=bool)
    out = [(pair_features(st, tables, tables.pairs, itself), itself, np.arange(n), np.zeros(n, bool))]
    for key, allowed in ((z, target), (o, target & ~st.is_free[o])):
        pick = np.flatnonzero(allowed)
        pick = np.sort(rng.choice(pick, min(int(hide_share * n), len(pick)), replace=False))
        hidden = itself[pick] | (key[pick][:, None] == key[None])
        out.append((pair_features(st, tables, tables.pairs[pick], hidden), hidden, pick, np.ones(len(pick), bool)))
    f, h, own, copy = zip(*out)
    return torch.cat(f), torch.from_numpy(np.concatenate(h)), np.concatenate(own), np.concatenate(copy)
