"""Build the numbers of the reaction finder, models/reactions.npz, from public sources.

    python scripts/build_reaction_table.py download FOLDER      # about 800 MB, most of it energies of the Materials Project
    python scripts/build_reaction_table.py build FOLDER         # about ten minutes on four cores; --output writes somewhere else

Needs pandas, pyarrow, scikit-learn, chemicals and cantera. One row per material that has really been made. Every number is measured if a
measurement exists, otherwise computed and corrected by a model trained on measured materials; the errors printed on the way are for materials
whose whole chemical system was held back. The lists of papers (names, starting materials in use, furnace recipes, fast reactions) are taken
over from the file that is there: they were collected from Kononova et al. 2019 and OpenAlex, see THIRD_PARTY.md.
"""
import argparse
import collections
import functools
import gzip
import itertools
import json
import os
import re
import sys
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models" / "reactions.npz"
BUCKET, RELEASE = "https://materialsproject-build.s3.amazonaws.com/", "collections/2025-09-25/"
METHODS = {"scan": "r2SCAN", "gga": "GGA_GGA%2BU", "mix": "GGA_GGA%2BU_R2SCAN"}
MEASURED = {"kingsbury": 28232538, "kim": 13464467}                 # figshare numbers of two open tables of formation energies
EV, R, T0 = 96485.332, 8.314462618, 298.15
GASES = "O2 N2 H2 F2 Cl2 H2O CO2 CO NH3 HCl HF SO2 SO3 H2S NO2".split()
LEFT_OUT = set("Tc Pm Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Xe Kr Ne He Ar".split())       # radioactive or noble
SALTS = {"NH4Cl": (-314.4, 94.6), "NH4F": (-464.0, 72.0), "NH4Br": (-270.8, 113.0), "NH4I": (-201.4, 117.0), "(NH4)2SO4": (-1180.9, 220.1),     # CRC Handbook: kJ/mol,
         "(NH4)2HPO4": (-1566.9, 188.0), "NH4H2PO4": (-1445.1, 152.0), "NH4HCO3": (-849.4, 120.9), "H3PO4": (-1284.4, 110.5)}                   # J/mol/K

# The package `chemicals` lists some materials with a wrong formula, e.g. iron(II) tungstate as FeOW. Found by comparing formulas with names.
RIGHT = dict(q.split() for q in """
    1303-60-2 Au2S, 1314-06-3 Ni2O3, 1315-03-3 V2S3, 1315-04-4 Sb2S5, 1315-06-6 SnSe, 1317-61-9 Fe3O4, 1344-95-2 CaSiO3, 7446-27-7 Pb3(PO4)2,
    7784-09-0 Ag3PO4, 7784-21-6 AlH3, 7785-87-7 MnSO4, 7787-59-9 BiOCl, 7790-85-4 CdWO4, 10031-54-6 EuSO4, 10179-73-4 Fe2SiO4, 12004-04-5 BaAl2O4,
    12004-36-3 Al2O, 12004-39-6 Al2TiO5, 12009-14-2 BaNb2O6, 12009-21-1 BaZrO3, 12014-28-7 Cd3P2, 12017-01-5 CoTiO3, 12018-34-7 Cr3O4,
    12020-60-9 EuO, 12020-66-5 EuSe, 12024-14-5 GaTe, 12024-20-3 Ga2O, 12030-14-7 InS, 12030-97-6 K2TiO3, 12031-66-2 LiTaO3, 12031-82-2 Li2TiO3,
    12034-89-8 SrNb2O6, 12035-32-4 Nd2S3, 12035-35-7 Nd2Te3, 12036-32-7 Pr2O3, 12036-35-0 Rh2O3, 12038-12-9 Pr2Te3, 12038-67-4 Re2S7, 12039-07-5 TiS,
    12042-78-3 CaAl2O4, 12055-62-8 Ho2O3, 12068-69-8 Bi2Se3, 12133-10-7 Dy2S3, 12134-77-9 Gd2S3, 12136-42-4 Ir2S3, 12159-66-9 Er2S3, 12163-22-3 Lu2Te3,
    12166-29-9 Sc2S3, 12166-44-8 Sc2Te3, 12168-52-4 FeTiO3, 12640-47-0 CoWO4, 13453-84-4 Li4SiO4, 13454-74-5 Ce2(WO4)3, 13465-93-5 Ag2WO4,
    13470-04-7 SrMoO4, 13520-87-1 VOCl, 13568-32-6 Mn2SiO4, 13587-35-4 CuWO4, 13702-38-0 BiAsO4, 13718-22-4 Rb2MoO4, 13762-51-1 KBH4,
    13765-74-7 Ag2MoO4, 13870-24-1 FeWO4, 13972-68-4 CdMoO4, 14013-15-1 MnMoO4, 14059-33-7 BiVO4, 16962-07-5 Al(BH4)3, 18933-05-6 Mn(OH)2,
    19783-14-3 Pb(OH)2, 20619-16-3 GeO, 21548-73-2 Ag2S, 25455-73-6 Ag2O2, 37773-49-2 PtCl4""".split(","))
UNCLEAR = {"12017-38-8", "12048-51-0", "12187-14-3", "13536-84-0", "13565-96-3", "14553-44-7", "15520-84-0", "60763-24-8"}


# ---- formulas -----------------------------------------------------------------------------------------------------------------
def parse(f):
    """Amounts per element of a formula with brackets, hydrates and decimals."""
    f = f.replace("·", "*").replace(" ", "")

    def group(s, i):
        c = collections.Counter()
        while i < len(s):
            if s[i] in "([{":
                g, i = group(s, i + 1)
            elif s[i] in ")]}":
                return c, i + 1
            else:
                m = re.match(r"[A-Z][a-z]?", s[i:])
                if not m:
                    raise ValueError(f)
                g, i = {m.group(): 1}, i + m.end()
            m = re.match(r"\d*\.?\d+|\d+", s[i:])
            n, i = float(m.group()) if m else 1., i + (m.end() if m else 0)
            for k, v in g.items():
                c[k] += v * n
        return c, i
    out = collections.Counter()
    for part in f.split("*"):
        m = re.match(r"\d+(\.\d+)?", part)
        for k, v in group(part[m.end() if m else 0:], 0)[0].items():
            out[k] += (float(m.group()) if m else 1.) * v
    return dict(out)


def key(c):
    """The same text for the same ratio of elements."""
    v = np.array([c[k] for k in sorted(c)])
    for d in range(1, 200):
        w = v / v.min() * d
        if np.abs(w - w.round()).max() < .004 * d:
            break
    w = w.round().astype(int)
    g = int(np.gcd.reduce(w))
    return "".join(f"{k}{n // g if n // g > 1 else ''}" for k, n in zip(sorted(c), w))


def organic(c):
    return "C" in c and "H" in c


# ---- download -----------------------------------------------------------------------------------------------------------------
def get(url):
    for attempt in range(3):
        try:
            return urllib.request.urlopen(url, timeout=300).read()
        except OSError as e:
            error = e
    raise error


def files_under(prefix):
    text = get(f"{BUCKET}?list-type=2&max-keys=1000&prefix={prefix}").decode()
    return [k.replace("&amp;", "&") for k in re.findall(r"<Key>([^<]*)</Key>", text) if "manifest" not in k and not k.endswith("/")]


def download(folder):
    jobs = {folder / f"{name}.json.gz": f"https://ndownloader.figshare.com/files/{n}" for name, n in MEASURED.items()}
    for name, method in METHODS.items():
        prefix = f"collections/thermo/version%3D2026-09-28/thermo_type%3D{method}/"
        path = next(k for k in files_under(prefix) if k.endswith(".parquet"))
        jobs[folder / f"{name}.parquet"] = BUCKET + urllib.request.quote(path)
    for part in ("summary", "elasticity"):
        for path in files_under(f"{RELEASE}{part}/"):
            if path.endswith("jsonl.gz"):
                jobs[folder / part / path.split(part + "/", 1)[1].replace("/", "_")] = BUCKET + urllib.request.quote(path)

    def fetch(job):
        path, url = job
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(get(url))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, jobs.items()))
    print(len(jobs), "files,", round(sum(p.stat().st_size for p in jobs) / 1e6), "MB")


# ---- what is known --------------------------------------------------------------------------------------------------------------
def lines(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(q) for q in f]


def _summary(path):
    return [(d["formula_pretty"], key(parse(d["formula_pretty"]))) for d in lines(path) if not d.get("deprecated") and not d["theoretical"]]


def _stiffness(path):
    out = []
    for d in lines(path):
        k, g, t = (d.get("bulk_modulus") or {}).get("vrh"), (d.get("shear_modulus") or {}).get("vrh"), d.get("debye_temperature")
        if t and k and g and g > 2 and 20 < t < 2500 and d.get("formula_pretty"):
            out.append((key(parse(d["formula_pretty"])), t))
    return out


def _computed(path):
    import pyarrow.parquet as pq
    d = pq.read_table(path, columns=["formula_pretty", "nsites", "volume", "formation_energy_per_atom", "energy_above_hull"]).to_pandas()
    d["vol"], d["key"] = d.volume / d.nsites, [key(parse(f)) for f in d.formula_pretty]
    return d.sort_values("formation_energy_per_atom").drop_duplicates("key").set_index("key")


def package_table(name):
    import chemicals
    import pandas as pd
    return pd.read_csv(os.path.join(os.path.dirname(chemicals.__file__), name), sep="\t")


def inorganic(cas):
    from chemicals import search_chemical
    if cas in UNCLEAR:
        return None
    try:
        c = parse(RIGHT.get(cas) or search_chemical(cas).formula)
    except Exception:                                               # not in the package's list
        return None
    return None if organic(c) else c


def measured_energies(folder):
    """Formation energies in eV per atom: median, spread between the tables, number of independent sources."""
    import pandas as pd
    rows = []
    for name, column in (("kingsbury", "expt_form_e"), ("kim", "e_form expt")):
        d = json.loads(gzip.decompress((folder / f"{name}.json.gz").read_bytes()))
        d = pd.DataFrame(d["data"], columns=d["columns"]).dropna(subset=[column])
        for f, e, source in zip(d.formula, d[column], d["reference"] if "reference" in d else ["Kim"] * len(d)):
            try:
                rows.append((key(parse(f)), e, "Kim" if "Kim" in str(source) else str(source)))
            except ValueError:
                continue
    d = package_table("Heat Capacity/CRC Standard Thermodynamic Properties of Chemical Substances.tsv").dropna(subset=["Hfs"])
    for cas, h in zip(d.CAS, d.Hfs):
        c = inorganic(cas)
        if c:
            rows.append((key(c), h / EV / sum(c.values()), "CRC"))
    g = pd.DataFrame(rows, columns=["key", "e", "source"]).groupby("key")
    return pd.DataFrame({"e": g.e.median(), "spread": g.e.max() - g.e.min(), "sources": g.source.nunique()})


def handbook():
    """Entropy per mol of atoms, melting and boiling points and heats of melting by formula."""
    s, tm, tb, hm = {}, {}, {}, {}
    d = package_table("Heat Capacity/CRC Standard Thermodynamic Properties of Chemical Substances.tsv")
    for cas, h, x in zip(d.CAS, d.Hfs, d.S0s):
        c = inorganic(cas) if x == x else None
        if c:
            s.setdefault(key(c), []).append((h if h == h else 0, x / sum(c.values())))
    d = package_table("Misc/Physical Constants of Inorganic Compounds.csv")
    for cas, m, b in zip(d.CAS, d.Tm, d.Tb):
        c = inorganic(cas) if m == m or b == b else None
        if c:
            for table, x in ((tm, m), (tb, b)):
                if x == x:
                    table.setdefault(key(c), []).append(x)
    d = package_table("Phase Change/CRC Handbook Heat of Fusion.tsv")
    for cas, h in zip(d.CAS, d.Hfus):
        c = inorganic(cas)
        if c and h == h:
            hm[key(c)] = h / sum(c.values())
    s, tm, tb = {k: min(v)[1] for k, v in s.items()}, {k: max(v) for k, v in tm.items()}, {k: max(v) for k, v in tb.items()}
    return s, tm | {"S": 388.4, "P": 860.}, tb, hm


def einstein(theta, t):
    x = theta / t
    return 3 * R * theta / np.expm1(x), 3 * R * (x / np.expm1(x) - np.log1p(-np.exp(-x)))


def theta_of(s):
    """Vibration temperature that gives the entropy s at room temperature."""
    from scipy.optimize import brentq
    return brentq(lambda q: einstein(q, T0)[1] - s, 5, 4000)


def nasa():
    """Heat contents of about 170 solids and their melts, each as one curve with a slope: {key: theta, A, S, Tm, Hm, cpL}."""
    import cantera as ct
    from scipy.optimize import least_squares
    phases, out, entropy, misfit = {}, {}, {}, []
    for s in ct.Species.list_from_file("nasa_condensed.yaml"):
        c = {k.capitalize(): v for k, v in s.composition.items()}
        m = re.match(r"(.+?)\(([^()]*)\)$", s.name)
        if m and "E" not in c and not organic(c):
            phases.setdefault(key(c), []).append((m[2], s.thermo.min_temp, s.thermo.max_temp, s.thermo, sum(c.values())))
            if m[2] != "L" and s.thermo.min_temp <= 300 and (x := s.thermo.s(T0) / 1e3 / sum(c.values())) > 1:
                entropy[key(c)] = x
    for k, v in phases.items():
        solid, melt = sorted((x for x in v if x[0] != "L"), key=lambda x: x[1]), [x for x in v if x[0] == "L"]
        cold = [x for x in solid if x[1] <= 300]
        if not cold:
            continue
        th, n = cold[0][3:]
        h0, s0, tm = th.h(T0), th.s(T0) / 1e3 / n, melt[0][1] if melt else None
        t, h = np.array([(t, (x.h(t) - h0) / 1e3 / n) for _, a, b, x, _ in solid for t in np.linspace(max(a, T0), b, 12)]).T
        if tm:
            t, h = t[t <= tm + 1], h[t <= tm + 1]
        if s0 < .3 or t.max() < 400:
            continue
        curve = lambda p, t: einstein(p[0], t)[0] - einstein(p[0], T0)[0] + p[1] * (t**2 - T0**2) / 2
        r = least_squares(lambda p: (curve(p, t) - h) / 1e3, [min(1500, theta_of(max(s0, 2))), .0026], bounds=([15, -.004], [2600, .03]))
        misfit.append(np.sqrt((r.fun**2).mean()) / h.max() * 1e3)
        out[k] = {"theta": r.x[0], "A": r.x[1], "S": s0}
        if tm:
            x, top = melt[0][3], max(min(melt[0][2], tm + 1500), tm + 1)
            out[k] |= {"Tm": tm, "Hm": ((x.h(tm) - h0) / 1e3 / n - curve(r.x, tm)) / 1e3, "cpL": (x.h(top) - x.h(tm)) / (top - tm) / 1e3 / n}
    print(f"heat contents of {len(out)} solids fitted within {100 * np.median(misfit):.1f} % (typical)")
    return out, entropy


# ---- what is learned -----------------------------------------------------------------------------------------------------------
def trees(n, share, x, y, cores=4):
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(n, min_samples_leaf=2, max_features=share, n_jobs=cores, random_state=0).fit(x, y)


def shares(keys, elements):
    """Share of every element in every material."""
    x = np.zeros((len(keys), len(elements)))
    for r, k in enumerate(keys):
        c = parse(k)
        for e, n in c.items():
            x[r, elements.index(e)] = n / sum(c.values())
    return x


def mixture(b, a, g):
    """Columns and amounts n >= 0 with a n = b and the lowest sum of n g. The columns of a start with the pure elements."""
    basis, b = np.arange(len(b)), b * (1 + 1e-7 * np.sqrt(np.arange(2, len(b) + 2)))
    for _ in range(200):
        m = a[:, basis]
        gain = np.linalg.solve(m.T, g[basis]) @ a - g
        j = int(np.argmax(gain))
        if gain[j] < 1e-7:
            break
        n, step = np.linalg.solve(m, b), np.linalg.solve(m, a[:, j])
        basis[int(np.argmin(np.where(step > 1e-11, n / np.maximum(step, 1e-11), np.inf)))] = j
    return basis, np.linalg.solve(a[:, basis], b)


def relatives(targets, known, x, e, base):
    """What the most stable mixture of measured relatives (rows `known`) says about each target.

    Share of its atoms in compounds, mean error of their computed energies, mean computed energy, largest share, mean measured energy, and the
    computed energy of the target above that mixture.
    """
    where, out = {}, np.zeros((len(targets), 6))
    inside = lambda i: tuple(np.flatnonzero(x[i] > 0).tolist())
    for i in known:
        where.setdefault(inside(i), []).append(i)
    for row, t in zip(out, targets):
        el = inside(t)
        rows = np.array([i for n in range(2, len(el) + 1) for c in itertools.combinations(el, n) for i in where.get(c, ()) if i != t], int)
        if len(rows):
            k, n = mixture(x[t, list(el)], np.c_[np.eye(len(el)), x[np.ix_(rows, el)].T], np.r_[np.zeros(len(el)), e[rows]])
            compound = k >= len(el)
            r, n = rows[k[compound] - len(el)], n[compound]
            if len(r):
                row[:5] = n.sum(), n @ (e - base)[r], n @ base[r], n.max(), n @ e[r]
        row[5] = base[t] - row[2]
    return out


def corrected(x, z, e, base, only_coarse, learn, ask, cores=1):
    """Correct computed energies: learn from the measured materials `learn`, answer for the materials `ask` = (rows, level) pairs.

    z, base: descriptors and computed energies on both levels, 0: r2SCAN or, if there is none, GGA; 1: GGA for all. Learning on both levels
    teaches the correction either kind. Where measured relatives hold all atoms of a material, as in Nb12O29 = 5 Nb2O5 + 2 NbO2, a second
    correction also sees how far these are off, because errors cancel in such a reaction.
    """
    usable = [learn[np.isfinite(base[k][learn]) & (np.abs(e - base[k])[learn] < 1)] for k in (0, 1)]
    anchors = [usable[0][~only_coarse[usable[0]]], usable[1]]
    lesson = [(usable[0], 0), (usable[1][~only_coarse[usable[1]]], 1)]
    y = np.concatenate([(e - base[k])[rows] for rows, k in lesson])

    def table(rows, k):
        r, coarse = np.zeros((len(rows), 6)), only_coarse[rows] | (k == 1)
        for level, here in ((0, ~coarse), (1, coarse)):
            parts = [q for q in np.array_split(rows[here], max(cores, 1)) if len(q)]
            if len(parts) > 1:
                with ProcessPoolExecutor(cores) as pool:
                    done = list(pool.map(relatives, parts, *[[q] * len(parts) for q in (anchors[level], x, e, base[level])]))
            else:
                done = [relatives(q, anchors[level], x, e, base[level]) for q in parts]
            if done:
                r[here] = np.concatenate(done)
        return z[k][rows], r

    seen = [table(*q) for q in lesson]
    plain = trees(300, .4, np.concatenate([q[0] for q in seen]), y, cores)
    second = trees(300, .4, np.concatenate([np.c_[q] for q in seen]), y, cores)
    spread = lambda model, q: np.std([t.predict(q.astype(np.float32)) for t in model.estimators_], 0)
    out = []
    for rows, k in ask:
        a, r = table(rows, k)
        whole, value, dev = r[:, 0] > .99, plain.predict(a), spread(plain, a)
        if whole.any():
            value[whole], dev[whole] = second.predict(np.c_[a, r][whole]), spread(second, np.c_[a, r][whole])
        out.append((base[k][rows] + value, dev, whole))
    return out


def energies(folder, made):
    """Formation energy of every known material: measured, or computed and corrected."""
    import pandas as pd
    from chemicals import periodic_table
    from sklearn.model_selection import GroupKFold
    m = measured_energies(folder)
    with ProcessPoolExecutor(3) as pool:
        c = dict(zip(METHODS, pool.map(_computed, [folder / f"{n}.parquet" for n in METHODS])))
    keys = sorted(set(made) | set(m.index))
    d = pd.DataFrame(index=keys)
    for n, t in c.items():
        d[n], d["hull_" + n] = t.formation_energy_per_atom.reindex(keys), t.energy_above_hull.reindex(keys)
    volume = {n: t.vol.reindex(keys) for n, t in c.items()}
    d["vol"] = volume["scan"].fillna(volume["gga"]).fillna(volume["mix"])
    d = d.join(m)
    d["base"] = d.scan.fillna(d.gga).fillna(d.mix)
    elements = sorted({e for k in keys for e in parse(k)})
    x = shares(keys, elements)
    facts = [getattr(periodic_table, e) for e in elements]
    general = [(x > 0).sum(1)]
    for a in (np.array([f.elneg or 1.6 for f in facts]), np.array([f.group or 3 for f in facts]), np.array([f.period for f in facts])):
        mean = x @ a
        general += [mean, np.sqrt(np.maximum(x @ a**2 - mean**2, 0)), np.where(x > 0, a, -99).max(1) - np.where(x > 0, a, 99).min(1)]
    z, base = [], []
    for scan, vol in ((d.scan, d.vol), (d.scan * np.nan, volume["gga"].fillna(volume["mix"]))):
        b = scan.fillna(d.gga).fillna(d.mix)
        z.append(np.c_[x, np.column_stack([np.asarray(f, float) for f in [b, scan.isna() * 1., d.gga.fillna(b) - b, d.mix.fillna(b) - b, vol, *general]])])
        base.append(b.values)
    e, only_coarse = d.e.values, d.scan.isna().values
    good = np.flatnonzero(np.isfinite(e) & (d.spread.values < .2) & (e > -4.8) & d.base.notna().values)
    system = np.array(["-".join(sorted(parse(k))) for k in keys])
    folds = [(good[a], [(good[b], 0), (good[b][np.isfinite(base[1][good[b]])], 1)]) for a, b in GroupKFold(12, shuffle=True, random_state=0).split(good, groups=system[good])]
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(corrected, *[[q] * len(folds) for q in (x, z, e, base, only_coarse)], *zip(*folds)))
    print(f"{len(keys)} materials, {int((only_coarse & d.base.notna()).sum())} of them only with a GGA energy; energies of measured materials in systems left out:")
    for k, what in enumerate(("best calculation there is", "GGA only")):
        rows = np.concatenate([q[1][k][0] for q in folds])
        value, dev, whole = (np.concatenate([q[k][n] for q in done]) for n in range(3))
        fair = np.abs(e - base[k])[rows] < 1
        for some, sel in ((what, fair), (f"{what}, with measured relatives", fair & whole)):
            r, error = np.abs(value - e[rows])[sel], (.01 + dev)[sel]
            print(f"  {some}: {len(r)} tested, typical error {np.median(r):.4f} eV per atom, mean {r.mean():.4f}, 90 % within {np.quantile(r, .9):.3f}; within one stated error {100 * (r < error).mean():.0f} %, two {100 * (r < 2 * error).mean():.0f} %")
    d["fixed"], d["dev"], d["held back"], known = np.nan, np.nan, np.nan, np.flatnonzero(d.base.notna().values)
    d.iloc[np.concatenate([q[1][0][0] for q in folds]), d.columns.get_loc("held back")] = np.concatenate([q[0][0] for q in done])
    (value, dev, _), = corrected(x, z, e, base, only_coarse, good, [(known, 0)], cores=4)
    d.iloc[known, d.columns.get_loc("fixed")], d.iloc[known, d.columns.get_loc("dev")] = value, dev
    return d, elements


def descriptors(d, keys, elements):
    """Composition, reduced mass and volume, and the entropy that Bartel's formula makes of them (Nat. Commun. 2018)."""
    from chemicals import periodic_table
    mass = np.array([getattr(periodic_table, e).MW for e in elements])
    x, reduced = shares(keys, elements), np.zeros(len(keys))
    for r, k in enumerate(keys):
        c = [(mass[elements.index(e)], n) for e, n in parse(k).items()]
        reduced[r] = sum((n + m) * a * b / (a + b) for i, (a, n) in enumerate(c) for b, m in c[i + 1:]) / (max(len(c) - 1, 1) * sum(n for _, n in c))
    vol = d.vol.reindex(keys).values
    vol = np.where(np.isnan(vol), 8 + .12 * (x @ mass), vol)
    base = d.base.reindex(keys).fillna(d.e.reindex(keys)).fillna(-1).values
    g = (-2.48e-4 * np.log(vol) - 8.94e-5 * reduced / vol) * T0 + .181 * np.log(T0) - .882
    return x, reduced, vol, base, -g / T0 * 96485.33, x @ np.log(mass)


@functools.cache
def debye_energy():
    """Energy / (3 R T) of a Debye solid on a grid of (Debye temperature / T)."""
    q = np.linspace(.02, 12, 600)
    return q, np.array([3 / x**3 * np.trapezoid(t**3 / np.expm1(t), t) for x in q for t in [np.linspace(1e-6, 1, 400) * x]])


def debye_entropy(theta):
    x = theta / T0
    return 3 * R * (4 / 3 * np.interp(x, *debye_energy()) - np.log(-np.expm1(-x)))


def debye_theta(s):
    from scipy.optimize import brentq
    return brentq(lambda t: float(debye_entropy(np.float64(t))) - s, 8, 3000)


HARD = lambda k: bool(set(parse(k)) & {"B", "C", "N", "Si"}) and not set(parse(k)) & {"O", "F", "Cl", "Br", "I", "H"}


def entropies(folder, d, elements, known):
    """Entropy per mol of atoms at room temperature: from stiffness (Debye temperature), corrected towards measured entropies."""
    import pandas as pd
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
    from sklearn.model_selection import KFold
    with ProcessPoolExecutor(4) as pool:
        found = [q for part in pool.map(_stiffness, sorted((folder / "elasticity").iterdir())) for q in part]
    theta = {}
    for k, t in found:
        theta.setdefault(k, []).append(t)
    keys = [k for k in d.index if len(parse(k)) > 1]
    place = {k: i for i, k in enumerate(keys)}
    x, reduced, vol, base, bartel, mass = descriptors(d, keys, elements)
    z = np.c_[x, np.log(reduced), np.log(vol), bartel, base, mass, d.hull_scan.reindex(keys).fillna(0).values]
    ks = [k for k in theta if k in place]
    i, y = np.array([place[k] for k in ks]), np.log([float(np.median(theta[k])) for k in ks])
    guess = np.zeros(len(i))
    for a, b in KFold(5, shuffle=True, random_state=0).split(i):
        guess[b] = trees(200, .4, z[i[a]], y[a]).predict(z[i[b]])
    print(f"Debye temperature, {len(i)} known: typical error for unseen materials {100 * np.median(np.abs(np.exp(guess - y) - 1)):.1f} %")
    full = trees(200, .4, z[i], y).predict(z)
    full[i] = .5 * guess + .5 * y                                   # half calculated, half learned
    stiff = debye_entropy(np.exp(full))
    ks = [k for k in known if k in place and 1.5 < known[k] < 75]
    i, y = np.array([place[k] for k in ks]), np.array([known[k] for k in ks])
    f = np.c_[x * 5, np.log(reduced), np.log(vol), bartel / 10, base, mass, vol / 10, 1 / vol * 10, reduced / vol, stiff / 5, np.exp(full) / 200]

    def fit(a, t, b):
        kernel = ConstantKernel(1.) * RBF(1.) + ConstantKernel(1.) * DotProduct(1.) + WhiteKernel(.02)
        return GaussianProcessRegressor(kernel, random_state=0).fit(a, (t - t.mean()) / t.std()).predict(b) * t.std() + t.mean()
    p = np.zeros(len(y))
    for a, b in KFold(5, shuffle=True, random_state=0).split(i):
        p[b] = fit(f[i[a]], y[a], f[i[b]])
    p = np.where([HARD(k) for k in ks], .3 * p + .7 * stiff[i], p)
    print(f"entropy, {len(y)} known: typical error for unseen materials {np.median(np.abs(p - y)):.2f} J per mol of atoms and K")
    out = np.clip(fit(f[i], y, f), 2.5, 75)
    out = np.where([HARD(k) for k in keys], .3 * out + .7 * stiff, out)      # few borides, carbides, nitrides and silicides are measured
    out[i] = y
    return pd.Series(out, index=keys)


def melting_points(d, elements, entropy, known, element_tm):
    import pandas as pd
    from sklearn.model_selection import GroupKFold
    keys = list(entropy.index)
    x, _, vol, base, bartel, mass = descriptors(d, keys, elements)
    tm, s = np.nan_to_num(np.array([element_tm.get(e, 300) for e in elements], float), nan=300), entropy.values
    theta = np.array([debye_theta(max(1.5, q)) for q in s])
    z = np.c_[x, np.where(x > 0, tm, 0).max(1), np.where(x > 0, tm, 9e9).min(1), x @ tm, x @ np.log(tm), base, s, theta, np.log(np.exp(mass) * vol**(2 / 3) * theta**2),
              vol, mass, d.hull_scan.reindex(keys).fillna(0).values, (x > 0).sum(1)]
    t = np.array([known.get(k, np.nan) for k in keys])
    i = np.flatnonzero(np.isfinite(t) & (t > 250))
    y, group, p = np.log(t[i]), np.array(["-".join(sorted(parse(keys[k]))) for k in i]), np.zeros(len(i))
    for a, b in GroupKFold(5, shuffle=True, random_state=0).split(i, groups=group):
        p[b] = trees(400, .5, z[i[a]], y[a]).predict(z[i[b]])
    print(f"melting point, {len(i)} known: typical error for unseen systems {100 * np.median(np.abs(np.exp(p - y) - 1)):.1f} %")
    out = np.exp(trees(400, .5, z[i], y).predict(z))
    out[i] = t[i]
    return pd.Series(out, index=keys)


# ---- the table ------------------------------------------------------------------------------------------------------------------
def melting_entropy(c):
    """Per mol of atoms and K, medians of measured salts and oxides, of sulfides and the like, and of alloys."""
    return 9.0 if set(c) & set("O F Cl Br I H N".split()) else 11.5 if set(c) & set("S Se Te Sb As P".split()) else 12.6


def gas_rows():
    import cantera as ct
    species, out, cp = {s.name: s.thermo for s in ct.Species.list_from_file("nasa_gas.yaml")}, [], []
    t = np.linspace(T0, 4000, 200)
    for n in GASES:
        th = species.get("CL2" if n == "Cl2" else "HCL" if n == "HCl" else n)
        h = np.array([th.h(x) - th.h(T0) for x in t]) / 1e3
        a = np.c_[t - T0, (t**2 - T0**2) / 2, -(1 / t - 1 / T0)]
        cp.append(np.linalg.lstsq(a / t[:, None], h / t, rcond=None)[0])
        out.append((n, parse(n), 0. if len(parse(n)) == 1 else th.h(T0) / 1e6, th.s(T0) / 1e3, 0, 0, np.nan, 0, 0, np.nan, .005, True, True, True))
    return out, np.array(cp)


def build(folder, output):
    import pandas as pd
    from chemicals import periodic_table
    from chemicals.phase_change import Hfus, Tb, Tm
    warnings.filterwarnings("ignore")
    with ProcessPoolExecutor(4) as pool:
        made = [q for part in pool.map(_summary, sorted((folder / "summary").iterdir())) for q in part]
    pretty = {}
    for f, k in made:
        pretty.setdefault(k, f)
    d, elements = energies(folder, pretty)
    s, tm, tb, hm = handbook()
    curve, s_nasa = nasa()
    everything = sorted(set(elements) | {e for k in s for e in parse(k)})
    facts = {e: getattr(periodic_table, e) for e in everything}
    cas = {e: f.CAS_standard or f.CAS for e, f in facts.items()}
    element_tm = {e: Tm(c) for e, c in cas.items()} | {"S": 388.4, "P": 860.}
    entropy = entropies(folder, d, elements, s | s_nasa)
    known_tm = tm | {k: v["Tm"] for k, v in curve.items() if "Tm" in v}
    guess_tm = melting_points(d, elements, entropy, known_tm, element_tm)

    rows, cp = gas_rows()
    for e in everything:
        if e in LEFT_OUT or e in ("O", "N", "H", "F", "Cl"):
            continue
        h, t = Hfus(cas[e]), element_tm[e]
        x = s.get(e, curve.get(e, {}).get("S"))
        x = 75.9 if e == "Hg" or x is None and e != "Br" else 76.1 if x is None else x
        h = (h if h is not None and h == h else 9.2 * t) / 1e3
        v = curve.get(e)
        v = (v["theta"], v["A"], v.get("Tm", t), v.get("Hm", h), v.get("cpL", 33.)) if v else (theta_of(min(x, 60)), .004, t, h, 33.)
        rows.append((e, {e: 1}, 0., x, *v, 704. if e == "P" else Tb(cas[e]), 0., True, False, True))
    for f, (h, x) in SALTS.items():
        c = parse(f)
        x /= sum(c.values())
        rows.append((f, c, h, x, theta_of(min(x, 60)), .0026, 463. if f == "NH4H2PO4" else 600., melting_entropy(c) * .5, 33., np.nan, .012, True, False, True))
    have = {key(r[1]) for r in rows if not r[12]}
    electronegativity, doubtful = lambda e: facts[e].elneg or 1.2, []
    for k, q in d.iterrows():
        c = parse(k)
        if k in have or set(c) & LEFT_OUT or len(c) < 2 or organic(c) or "H" in c and set(c) <= set("H N O F Cl Br I S Se P C".split()):
            continue
        above = min([v for v in (q.hull_scan, q.hull_gga, q.hull_mix) if v == v], default=0.)
        measured = q.e == q.e and q.spread < .3 and (above > 1 or not abs(q.e - q.base) > 1)       # so far above others a calculation went wrong
        e = q.e if measured else q.fixed
        error = .012 + (q.spread if q.spread == q.spread else 0) / 2 if measured else .01 + (q.dev if q.dev == q.dev else .08)
        if measured and q.sources == 1 and above < .1 and abs(q.e - q["held back"]) > .3:
            # one source against a calculation that finds the material stable: nobody knows which is right, so take the mean and say so
            e, error, measured, doubtful = (q.e + q["held back"]) / 2, .012 + abs(q.e - q["held back"]) / 2, False, [*doubtful, pretty.get(k, k)]
        if e != e or e < -5 or e > .6:
            continue
        f = curve.get(k)
        x, t, sure = entropy.get(k, np.nan), known_tm.get(k, np.nan), k in known_tm
        if f:
            v, x = [f["theta"], f["A"], f.get("Tm", t), f.get("Hm", np.nan), f.get("cpL", 33.)], f["S"] if f["S"] > 1 else x
        else:
            v = [theta_of(np.clip(x, 1.5, 60)), .0026, t, np.nan, 33.]
        if sure and v[3] != v[3]:
            v[3] = hm[k] / 1e3 if k in hm and abs(hm[k] / v[2] - 9.3) > .35 else melting_entropy(c) * v[2] / 1e3
        elif not sure:
            v[1], v[2] = min(v[1], .012), max(guess_tm.get(k, 1500.), 320.)
            v[3] = melting_entropy(c) * v[2] / 1e3
        name = pretty.get(k) or "".join(a + (f"{c[a]:g}" if c[a] != 1 else "") for a in sorted(c, key=electronegativity))
        rows.append((name, parse(name), e * 96.48533 * sum(parse(name).values()), x, *v, tb[k] if k in tb and tb[k] > v[2] else np.nan, error, measured, False, sure))
    w = pd.DataFrame(rows, columns="name comp H S theta A Tm Hm cpL Tb error measured gas melting_known".split())
    w.loc[~w.gas, "S"] = w.S * [sum(c.values()) for c in w.comp]    # per formula from here on
    print(f"{len(w)} materials, {int(w.measured.sum())} with a measured energy; measured once and doubtful: {', '.join(doubtful)}")
    names = sorted({e for c in w.comp for e in c})
    r, c, v = zip(*[(i, names.index(e), n) for i, comp in enumerate(w.comp) for e, n in comp.items()])
    short = lambda x, digits: np.round(np.asarray(x, np.float32), digits)
    with np.load(MODEL) as f:
        old, records = {}, json.loads(f["records"].tobytes())
        for i, n in enumerate(f["names"].tolist()):
            old.setdefault(str(i), n)
    first = {}
    for i, n in enumerate(w.name):
        first.setdefault(n, i)
    records = {k: t if k == "titles" else {str(first[old[i]]): q for i, q in t.items() if old[i] in first} for k, t in records.items() if k != "pairs"}
    np.savez_compressed(output, names=np.array(w.name.tolist()), elements=np.array(names), rows=np.array(r, np.int32), cols=np.array(c, np.int16), vals=np.array(v, np.float32),
                        H=short(w.H, 2), S=short(w.S, 1), theta=short(w.theta, 0), A=short(w.A, 4), Tm=short(w.Tm, 0), Hm=short(w.Hm * 1e3, 0), cpL=short(w.cpL, 1), Tb=short(w.Tb, 0),
                        error=short(w.error, 3), measured=w.measured.values.astype(bool), gas=w.gas.values.astype(bool), melting_known=w.melting_known.values.astype(bool), gas_cp=cp,
                        mass=np.array([facts[e].MW for e in names]), records=np.frombuffer(json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode(), np.uint8))


_finder = None


def _flash(path, fuel=None, feeds=()):
    global _finder
    if _finder is None:
        sys.path.insert(0, str(MODEL.parents[1]))
        from matengine.reactions.finder import Finder
        from matengine.reactions.thermo import Table
        _finder = Finder(Table(path))
        _finder.pairs = {}                                          # work everything out again
    return "".join("01"[fuel != b and _finder.flash(fuel, b)] for b in feeds) if feeds else _finder


def pairs(path):
    """Which everyday powders can go off in pairs? The finder looks this up, because working it out takes 5 ms per pair."""
    f = _flash(path)
    t = f.table
    powder = sorted({int(i) for i in [*f.stock, *f.salts, *np.flatnonzero(t.simple)] if not t.gas[i]})
    fuels, feeds = [i for i in powder if f.fuels[i]], [i for i in powder if f.feeds[i]]
    with ProcessPoolExecutor(4) as pool:
        flash = list(pool.map(_flash, [path] * len(fuels), fuels, [feeds] * len(fuels)))
    with np.load(path) as z:
        z = {k: z[k] for k in z.files}
    records = json.loads(z["records"].tobytes()) | {"pairs": {"fuels": fuels, "feeds": feeds, "flash": flash}}
    z["records"] = np.frombuffer(json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode(), np.uint8)
    np.savez_compressed(path, **z)
    print(f"{len(fuels)} fuels with {len(feeds)} everyday powders: {sum(q.count('1') for q in flash)} pairs can go off")


def compare(path):
    """How much does a new table differ from the one in use?"""
    with np.load(MODEL) as a, np.load(path) as b:
        for k in a.files:
            if a[k].shape != b[k].shape:
                print(f"{k}: other size {a[k].shape} {b[k].shape}")
            elif not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"):
                print(f"{k}: {np.mean(~(a[k] == b[k]) & ~((a[k] != a[k]) & (b[k] != b[k]))):.4%} of the values differ" + (f", largest difference {np.nanmax(np.abs(a[k] - b[k])):g}" if a[k].dtype.kind == "f" else ""))
            else:
                print(f"{k}: the same")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["download", "build", "pairs", "compare"])
    p.add_argument("folder", type=Path, help="where the downloads are kept (pairs, compare: a table)")
    p.add_argument("--output", type=Path, default=MODEL)
    a = p.parse_args()
    if a.what == "download":
        download(a.folder)
    elif a.what == "build":
        build(a.folder, a.output)
        pairs(a.output)
    elif a.what == "pairs":
        pairs(a.folder)
    else:
        compare(a.folder)
