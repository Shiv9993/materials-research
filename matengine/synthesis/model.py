"""Evidence attention: predict a distribution over synthesis recipes by weighting published recipes.

DiffSyn learns to denoise random numbers into a recipe. Here the prediction *is* a weighted set of real recipes,
and only the weights are learned. The training loss, the energy score between predicted and true recipe
distributions, is then an exact quadratic form in precomputed distances: no sampling, no noise schedule.
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import Recipes, Structures
from .features import SystemTables, pair_features, training_features

LOSS = (2.0, 0.5, 3.0)       # weights of the rank, squared and Euclidean terms
SHORTLIST = 300              # systems kept per query after the linear stage
HIDDEN_SHARE = 0.3           # share of each batch in which same-zeolite or same-OSDA evidence is hidden
TILT = 2.0                   # how strongly atypical recipes are down-weighted; 0 = calibrated distribution


class Attention(nn.Module):
    """Score of each training system: a linear stage picks the shortlist, a small network refines it."""

    def __init__(self, features, width=64, dropout=0.1):
        super().__init__()
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("std", torch.ones(features))
        self.linear = nn.Linear(features, 1, bias=False)
        self.net = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.net[-1].weight)

    def coarse(self, x):
        return self.linear((x - self.mean) / self.std).squeeze(-1)

    def fine(self, x):
        x = (x - self.mean) / self.std
        return (self.linear(x) + self.net(x)).squeeze(-1)

    @torch.no_grad()
    def shortlist(self, x, hidden=None, k=SHORTLIST):
        score = torch.cat([self.coarse(b) for b in x.split(256)])
        if hidden is not None:
            score = score.masked_fill(hidden, -1e9)
        top = score.topk(min(k, x.shape[1]), 1).indices
        return top, torch.gather(x, 1, top[..., None].expand(-1, -1, x.shape[-1]))

    @torch.no_grad()
    def weights(self, x):
        top, near = self.shortlist(x)
        return torch.zeros(x.shape[:2]).scatter(1, top, torch.softmax(self.fine(near), 1))


def energy_loss(w, own, tables):
    """Exact energy score of the weighted recipe set against the true recipes of each query system.
    The squared term measures the distance to a typical recipe and pulls the prediction together."""
    loss = 0.0
    for c, m, proper in zip(LOSS, (tables.rank, tables.square, tables.euclid), (True, False, True)):
        loss = loss + c * (w * m[own]).sum(1)
        if proper:
            loss = loss - 0.5 * c * ((w @ m) * w).sum(1)
    return loss.mean()


def fit_member(tables, data, is_target, seed=0, steps=(250, 350), batch=(96, 192), lr=(0.05, 4e-3)):
    """Train one attention model. About a minute on one CPU core."""
    x, hidden, own, copy = data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Attention(x.shape[-1])
    sample = x.reshape(-1, x.shape[-1])[::11]
    model.mean.copy_(sample.mean(0))
    model.std.copy_(sample.std(0) + 1e-6)

    usable = is_target[own]
    p = (1 - HIDDEN_SHARE) * _uniform(usable & ~copy) + HIDDEN_SHARE * _uniform(usable & copy)
    own_t = torch.from_numpy(own)

    def run(params, optimiser, n_steps, size, rate, warm, forward):
        opt = optimiser(params, lr=rate)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=n_steps, pct_start=warm)
        for _ in range(n_steps):
            b = torch.from_numpy(rng.choice(len(own), min(size, int((p > 0).sum())), replace=False, p=p))
            loss = energy_loss(forward(b), own_t[b], tables)
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()

    # stage 1: linear scores over every training system, which also learns the shortlist
    run(model.linear.parameters(), torch.optim.Adam, steps[0], batch[0], lr[0], 0.2,
        lambda b: torch.softmax(model.coarse(x[b]).masked_fill(hidden[b], -1e9), 1))
    # stage 2: network on the shortlist; the loss still sees the full weight vector
    top, near = model.shortlist(x, hidden)
    masked = torch.gather(hidden, 1, top)
    model.train()
    run(model.parameters(), lambda ps, lr: torch.optim.AdamW(ps, lr=lr, weight_decay=1e-3), steps[1], batch[1], lr[1], 0.15,
        lambda b: torch.zeros(len(b), len(tables)).scatter(
            1, top[b], torch.softmax(model.fine(near[b]).masked_fill(masked[b], -1e9), 1)))
    return model.eval()


def _uniform(mask):
    return mask / max(mask.sum(), 1)


@dataclass
class Prediction:
    """A distribution over published recipes for one material."""

    rows: np.ndarray          # recipe indices with non-zero probability
    p: np.ndarray             # their probabilities
    known: bool               # True if recipes for exactly this material were in the training data

    def sample(self, n, seed=0):
        """n recipe indices (systematic resampling: lower noise than independent draws)."""
        rng = np.random.default_rng(seed)
        c = np.cumsum(self.p)
        i = np.searchsorted(c, (rng.random() + np.arange(n)) / n * c[-1])
        return rng.permutation(self.rows[np.minimum(i, len(self.rows) - 1)])


class RecipeModel:
    """Ensemble of evidence-attention models over a fixed set of published recipes."""

    def __init__(self, recipes=None, structures=None):
        self.recipes = recipes or Recipes.load()
        self.structures = structures or Structures.load()
        self.members, self.seconds = [], 0.0

    # ------------------------------------------------------------ training
    def fit(self, rows, seeds=range(4), verbose=False):
        start = time.time()
        self._index(rows)
        data = training_features(self.structures, self.tables)
        target = ~self.structures.is_dense[self.tables.pairs[:, 0]]
        for seed in seeds:
            self.members.append(fit_member(self.tables, data, target, seed))
            if verbose:
                print(f"member {len(self.members)} trained, {time.time() - start:.0f} s so far", flush=True)
        self.seconds = time.time() - start
        return self

    def _index(self, rows):
        r = self.recipes
        self.tables = SystemTables(r, rows)
        self._quantile = torch.tensor(r.quantile[self.tables.rows], dtype=torch.float32)
        self._scaled = torch.tensor(r.scaled[self.tables.rows], dtype=torch.float32)

    # ------------------------------------------------------------ prediction
    def system_weights(self, pairs):
        """Attention over training systems for (Q, 2) zeolite/OSDA index pairs."""
        x = pair_features(self.structures, self.tables, pairs)
        return torch.stack([m.weights(x) for m in self.members]).mean(0).numpy()

    def predict_pairs(self, pairs, tilt=TILT):
        """One Prediction per (zeolite index, OSDA index) pair."""
        pairs = np.asarray(pairs).reshape(-1, 2)
        known = {tuple(p) for p in self.tables.pairs}
        return [self._to_recipes(w, tuple(p) in known, tilt) for w, p in zip(self.system_weights(pairs), pairs)]

    def predict(self, zeolite, osda, tilt=TILT):
        """Prediction for a zeolite code and an OSDA SMILES string (or 'OSDA-free')."""
        return self.predict_pairs([self.structures.pair(zeolite, osda)], tilt)[0]

    def _to_recipes(self, w, known, tilt):
        t = self.tables
        p = (w / t.n)[t.of_row]                                  # recipes of one system share its weight
        near = np.flatnonzero(p > 1e-5 * p.max())
        p = p[near] / p[near].sum()
        if tilt > 0:
            # expected distance of each recipe to the predicted mixture, relative to an average recipe of the mixture
            k, q = torch.from_numpy(near), torch.tensor(p, dtype=torch.float32)
            odd = (torch.cdist(self._quantile[k], self._quantile[k], p=1) @ q / 12 / t.rank.mean()
                   + torch.cdist(self._scaled[k], self._scaled[k]) @ q / t.typical_euclid).numpy()
            odd = odd / (p @ odd)
            p = p * np.exp(-tilt * (odd - odd.min()))
            p /= p.sum()
        return Prediction(t.rows[near], p, known)

    # ------------------------------------------------------------ storage (plain arrays, no pickles)
    def save(self, path):
        arrays = {f"{i}/{k}": v.numpy() for i, m in enumerate(self.members) for k, v in m.state_dict().items()}
        meta = json.dumps(dict(members=len(self.members), train_seconds=round(self.seconds, 1), typical_euclid=self.tables.typical_euclid))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, rows=self.tables.rows.astype(np.int32), meta=np.array(meta), **arrays)

    @classmethod
    def load(cls, path, recipes=None, structures=None):
        self = cls(recipes, structures)
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
            self._index(f["rows"])
            self.seconds, self.tables.typical_euclid = meta["train_seconds"], meta["typical_euclid"]
            for i in range(meta["members"]):
                state = {k.split("/", 1)[1]: torch.from_numpy(f[k]) for k in f.files if k.startswith(f"{i}/")}
                m = Attention(len(state["mean"]))
                m.load_state_dict(state)
                self.members.append(m.eval())
        return self
