"""Literature recipes (ZeoSyn, as released with DiffSyn) and what is known about each structure."""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "synthesis"
DENSE = "Dense/Amorphous"          # failed syntheses; useful as evidence, never a target
OSDA_FREE = "OSDA-free"
TRAIN, VAL, TEST = 0, 1, 2


@dataclass
class Recipes:
    """One row per published recipe: 10 gel ratios, crystallisation temperature (deg C) and time (h)."""

    raw: np.ndarray            # (N, 12) physical units
    scale: np.ndarray          # (12,) largest value of each parameter
    names: list
    zeolite: np.ndarray        # (N,) index into Structures.zeolites
    osda: np.ndarray           # (N,) index into Structures.osdas
    split: np.ndarray          # DiffSyn's own train / validation / test split
    doi: np.ndarray
    dois: np.ndarray
    precursors: np.ndarray
    precursor_names: np.ndarray
    year: np.ndarray
    quantiles: np.ndarray
    quantile_refs: np.ndarray

    @classmethod
    def load(cls, path=DATA / "recipes.npz"):
        with np.load(path) as f:
            return cls(**{k: (list(f[k]) if k == "names" else f[k]) for k in cls.__dataclass_fields__})

    def __len__(self):
        return len(self.raw)

    @cached_property
    def quantile(self):
        """Every parameter mapped to [0, 1] by its rank in the literature."""
        return self.to_quantile(self.raw)

    @cached_property
    def scaled(self):
        return self.raw / self.scale

    def to_quantile(self, x):
        """Mid-rank quantile transform. A small tolerance makes equal values map to equal quantiles
        although the stored numbers carry float32 rounding noise."""
        x = np.asarray(x, float)
        out = np.empty_like(x)
        for j, q in enumerate(self.quantiles):
            v = x[:, j]
            eps = 1e-6 * np.abs(v) + 1e-9
            out[:, j] = 0.5 * (np.interp(v + eps, q, self.quantile_refs) + np.interp(v - eps, q, self.quantile_refs))
            out[v <= q[0] + eps, j] = 0
            out[v >= q[-1] - eps, j] = 1
        return out

    def systems(self, rows):
        """Unique (zeolite, OSDA) pairs among `rows`, and the pair each row belongs to."""
        pairs, inverse = np.unique(np.c_[self.zeolite[rows], self.osda[rows]], axis=0, return_inverse=True)
        return pairs, inverse.ravel()


class Structures:
    """Pairwise similarity between zeolite frameworks and between organic templates (OSDAs)."""

    def __init__(self, **tables):
        self.__dict__.update(tables)
        self.zeolites, self.osdas = list(self.zeolites), list(self.osdas)
        self.is_dense = np.array([z == DENSE for z in self.zeolites])
        self.is_free = np.array([o == OSDA_FREE for o in self.osdas])
        self._zeolite_tables()
        self._osda_tables()

    @classmethod
    def load(cls, path=DATA / "structures.npz"):
        with np.load(path) as f:
            t = {k: f[k] for k in f.files}
        t["fingerprints"] = np.unpackbits(t["fingerprints"], axis=1)
        return cls(**t)

    def _zeolite_tables(self):
        fill = lambda m: np.where(np.isfinite(m), m, np.nanmedian(m))
        self.z_descriptor = np.minimum(_rms(self.zeo_desc), 3)
        self.z_soap, self.z_soap_known = fill(self.soap), np.isfinite(self.soap)
        self.z_graph, self.z_amd = fill(self.graph), np.log1p(fill(self.amd))
        self.z_binding = np.nan_to_num(self.bind_z, nan=0.0)
        self.z_binding_known = np.isfinite(self.bind_z)

    def _osda_tables(self):
        fp = self.fingerprints.astype(np.float32)
        common, bits = fp @ fp.T, fp.sum(1)
        tanimoto = common / np.maximum(bits[:, None] + bits[None] - common, 1)
        np.fill_diagonal(tanimoto, 1)
        self.o_tanimoto = tanimoto
        self.o_descriptor = np.minimum(_rms(self.osda_desc), 3)
        names = list(self.osda_desc_names)
        gap = lambda name: np.minimum(np.abs(np.subtract.outer(*[self.osda_desc[:, names.index(name)]] * 2)), 3)
        self.o_charge, self.o_volume = gap("formal_charge"), gap("volume_mean_0")
        self.o_binding = np.nan_to_num(self.bind_o, nan=0.0)
        self.o_binding_known = np.isfinite(self.bind_o)

    def pair(self, zeolite, osda):
        """Index of a (zeolite code, OSDA SMILES) pair; accepts any SMILES spelling of a known OSDA."""
        if zeolite not in self.zeolites:
            raise KeyError(f"unknown zeolite {zeolite!r}; {len(self.zeolites)} framework codes are available")
        if osda not in self.osdas:
            osda = self._find_osda(osda)
        return self.zeolites.index(zeolite), self.osdas.index(osda)

    def _find_osda(self, smiles):
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"not a valid SMILES string: {smiles!r}")
        canonical = Chem.MolToSmiles(mol)
        for known in self.osdas:
            if known != OSDA_FREE and (m := Chem.MolFromSmiles(known)) is not None and Chem.MolToSmiles(m) == canonical:
                return known
        self.add_osda(canonical)
        return canonical

    def add_osda(self, smiles, seed=0):
        """Register a template that has never been used in a published recipe."""
        from .osda import describe
        desc, fp = describe(smiles, list(self.osda_desc_names), seed)
        self.osdas.append(smiles)
        self.osda_desc = np.vstack([self.osda_desc, ((desc - self.osda_desc_mean) / self.osda_desc_scale).astype(np.float32)])
        self.fingerprints = np.vstack([self.fingerprints, fp])
        n = len(self.osdas)
        bind = np.full((n, n), np.nan, np.float32)
        bind[:-1, :-1] = self.bind_o
        self.bind_o = bind
        self.is_free = np.append(self.is_free, False)
        self._osda_tables()


def _rms(x):
    """Root-mean-square distance between all rows, in blocks to keep memory small."""
    x = np.asarray(x, np.float32)
    sq = (x ** 2).sum(1)
    d = np.maximum(sq[:, None] + sq[None] - 2 * x @ x.T, 0) / x.shape[1]
    np.fill_diagonal(d, 0)
    return np.sqrt(d)
