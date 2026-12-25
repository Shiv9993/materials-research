"""Turn the public DiffSyn release into two small, pickle-free files used by matengine.

    git clone --depth 1 https://github.com/eltonpan/zeosyn_gen <dir>
    python scripts/build_synthesis_data.py <dir>

The DiffSyn dataset ships as a pickle, which can run arbitrary code when loaded, so it is read with an
allow-list unpickler: only tensors, numpy arrays and two scikit-learn scalers can be constructed.
The train / validation / test split is the authors' own (same calls, same seeds).
"""
import collections
import io
import json
import pickle
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "data" / "synthesis"


# ---------------------------------------------------------------- safe loading
class Stub:
    """Stands in for classes we do not need (torch_geometric graphs, the dataset object)."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"_state": state})


class StorageUnpickler(pickle.Unpickler):
    """For tensor storages nested inside the pickle."""

    def find_class(self, module, name):
        if module == "torch" and name.endswith("Storage"):
            return getattr(torch, name)
        if module == "torch.storage" and name in ("TypedStorage", "UntypedStorage"):
            return getattr(torch.storage, name)
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")


_restricted = types.ModuleType("restricted_pickle")
_restricted.Unpickler = StorageUnpickler
_restricted.load = lambda f, **kw: StorageUnpickler(f, **kw).load()


def _load_storage(blob):
    return torch.load(io.BytesIO(blob), pickle_module=_restricted, weights_only=False)


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "ZeoSynGenDataset" or module.startswith("torch_geometric"):
            return Stub
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return torch._utils._rebuild_tensor_v2
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return _load_storage
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module.startswith("numpy") and name in ("_reconstruct", "ndarray", "dtype", "scalar"):
            import numpy._core.multiarray as core
            return {"ndarray": np.ndarray, "dtype": np.dtype}.get(name) or getattr(core, name)
        if module.startswith("numpy") and name == "_frombuffer":
            return lambda buf, dtype, shape, order: np.frombuffer(buf, dtype=dtype).reshape(shape, order=order)
        if module.startswith("sklearn.preprocessing") and name in ("QuantileTransformer", "StandardScaler"):
            import sklearn.preprocessing as sp
            return getattr(sp, name)
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")


def load_pickle(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


# ---------------------------------------------------------------- structure tables
def square(codes, a, b, values):
    """Symmetric matrix from (code, code, value) rows; missing pairs stay NaN, the diagonal is 0."""
    index = {c: i for i, c in enumerate(codes)}
    m = np.full((len(codes), len(codes)), np.nan, np.float32)
    for x, y, v in zip(a, b, values):
        if x in index and y in index:
            m[index[x], index[y]] = m[index[y], index[x]] = v
    np.fill_diagonal(m, 0)
    return m


def binding_similarity(table, zeolites, osdas):
    """Correlation of host-guest binding-energy profiles (atomistic simulations, not recipes)."""
    codes, energies = list(table["zeo"]), table.drop(columns=["zeo"])
    v = energies.to_numpy(float)
    v = np.nan_to_num((v - np.nanmean(v, 0)) / (np.nanstd(v, 0) + 1e-6))
    v = v - v.mean(1, keepdims=True)

    def corr(rows, names, wanted):
        rows = rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-9)
        c, index = rows @ rows.T, {n: i for i, n in enumerate(names)}
        k = np.array([index.get(w, -1) for w in wanted])
        out = c[np.ix_(k, k)].astype(np.float32)
        out[(k < 0)] = np.nan
        out[:, k < 0] = np.nan
        return out

    return corr(v, codes, zeolites), corr(v.T, list(energies.columns), osdas)


def fingerprints(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = np.zeros((len(smiles), 2048), np.uint8)
    for i, s in enumerate(smiles):
        mol = None if s == "OSDA-free" else Chem.MolFromSmiles(s)
        if mol is not None:
            fps[i] = gen.GetFingerprintAsNumPy(mol)
    return fps


# ---------------------------------------------------------------- main
def main(root):
    data = Path(root) / "data"
    ds = load_pickle(data / "ZeoSynGen_dataset.pkl")
    names = list(ds.ratio_names) + list(ds.cond_names)
    q = ds.x_syn_ratio.numpy().astype(np.float32)
    raw = np.stack([ds.qts[c].inverse_transform(q[:, [i]]).ravel() for i, c in enumerate(names)], 1).astype(np.float32)
    zeo, osda = np.array(ds.y_zeo1_code), np.array(ds.y_osda1_smiles)
    present = np.array([all(map(bool, t)) for t in zip(ds.y_zeo1_graph_present, ds.y_zeo1_feat_present,
                                                      ds.y_osda1_graph_present, ds.y_osda1_feat_present)])

    # authors' split: 20 % of (zeolite, OSDA) systems for test, then 12.5 % of the remaining recipes for validation
    systems = json.load(open(data / "zeo_osda_systems.json"))
    train_sys, test_sys = train_test_split(systems, test_size=0.2, random_state=0)
    by = collections.defaultdict(list)
    for i in np.flatnonzero(present):
        by[zeo[i], osda[i]].append(i)
    rest = [i for z, o in train_sys for i in by[z, o]]
    test = [i for z, o in test_sys for i in by[z, o]]
    train, val = train_test_split(rest, test_size=0.125, random_state=0)
    split = np.full(len(q), -1, np.int8)
    split[train], split[val], split[test] = 0, 1, 2

    keep = np.flatnonzero(split >= 0)
    zeolites, z = np.unique(zeo[keep], return_inverse=True)
    osdas, o = np.unique(osda[keep], return_inverse=True)
    dois, d = np.unique(np.array([str(x) for x in ds.doi])[keep], return_inverse=True)
    precs, p = np.unique(np.array([str(x) for x in ds.x_prec])[keep], return_inverse=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "recipes.npz", raw=raw[keep], scale=raw.max(0), names=np.array(names),
        zeolite=z.astype(np.int16), osda=o.astype(np.int16), split=split[keep],
        doi=d.astype(np.int16), dois=dois, precursors=p.astype(np.int16), precursor_names=precs,
        year=np.array([float(y) if y is not None else np.nan for y in ds.year], np.float32)[keep],
        quantiles=np.stack([ds.qts[c].quantiles_.ravel() for c in names]), quantile_refs=ds.qts[names[0]].references_)

    zf, of = ds.y_zeo1_feat.numpy()[keep], ds.y_osda1_feat.numpy()[keep]
    zeo_desc = np.stack([zf[z == i][0] for i in range(len(zeolites))])
    osda_desc = np.stack([of[o == i][0] for i in range(len(osdas))])
    assert np.allclose(zeo_desc[z], zf) and np.allclose(osda_desc[o], of), "descriptors must be a function of the structure"
    graph = pd.read_csv(data / "zeolite_graph_distance.csv")
    amd = pd.read_csv(data / "zeolite_amd_distance_matrix.csv", index_col=0)
    amd = amd.stack().reset_index()
    bind_z, bind_o = binding_similarity(pd.read_csv(data / "zeolite_binding_energy.csv").drop(columns=["Unnamed: 0"]), zeolites, osdas)
    scaler = load_pickle(data / "scalers" / "osda_feat_scaler.pkl")
    np.savez_compressed(
        OUT / "structures.npz", zeolites=zeolites, osdas=osdas, zeo_desc=zeo_desc, osda_desc=osda_desc,
        zeo_desc_names=np.array(ds.zeo_feat_names), osda_desc_names=np.array(ds.osda_feat_names),
        osda_desc_mean=scaler.mean_, osda_desc_scale=scaler.scale_,
        soap=square(zeolites, graph.Zeo1, graph.Zeo2, graph.SOAP), graph=square(zeolites, graph.Zeo1, graph.Zeo2, graph.D),
        amd=square(zeolites, amd.iloc[:, 0], amd.iloc[:, 1], amd.iloc[:, 2]),
        bind_z=bind_z, bind_o=bind_o, fingerprints=np.packbits(fingerprints(osdas), axis=1))
    for f in ("recipes.npz", "structures.npz"):
        print(f, f"{(OUT / f).stat().st_size / 1e6:.2f} MB")
    print({"recipes": len(keep), "zeolites": len(zeolites), "OSDAs": len(osdas), "papers": len(dois),
           "train/val/test": [int((split == s).sum()) for s in (0, 1, 2)]})


if __name__ == "__main__":
    main(sys.argv[1])
