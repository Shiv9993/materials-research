"""Checks of the fast-reaction finder on published reactions (data/reactions).

    python benchmarks/reactions.py published   # seconds or furnace? both sealed tests and all other published reactions (seconds)
    python benchmarks/reactions.py offered     # does it offer the fast ways that papers have shown? (half a minute on four cores)
    python benchmarks/reactions.py possible    # furnace recipes it has never seen: does it call them possible?
    python benchmarks/reactions.py days        # materials that take a day or more in the furnace: how many have a fast way? (a minute)
    python benchmarks/reactions.py web         # the same questions to the JavaScript copy in web/ (needs node; a minute)

Results go to results/reactions. The rule for "seconds or furnace" was committed before each sealed test. The first test (commit
d29afc1) gave 114 of 120 right. The rule was then corrected once (nothing is fast without a fuel or a salt exchange), committed
(95b57f2) and tested on 135 new reactions: 135 right. Only that second test is a fair one for the rule as it is now.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from matengine.reactions import Finder, Reaction, front_speed  # noqa: E402
from matengine.reactions.thermo import R, T0  # noqa: E402

DATA, OUT = ROOT / "data" / "reactions", ROOT / "results" / "reactions"
FAST = {"development": "development_fast.json", "sealed 1": "sealed1_fast.json", "sealed 2": "sealed2_fast.json"}
HARD = [("3 MnCl2 + Mg3N2 -> Mn3N2 + 3 MgCl2", "10.1021/acs.chemmater.9b01565"), ("Al + 2 B -> AlB2", "openalex W2361298275"),
        ("Si + 3 B -> SiB3", "10.1515/ijmr-2020-1111002"), ("Si + 6 B -> SiB6", "10.1515/ijmr-2020-1111002"), ("Mg + C + 3 Ni -> MgCNi3", "openalex W2378276801"),
        ("Si + C -> SiC", "10.1111/jace.71437"), ("4 B + C -> B4C", "10.3390/ma6051903"), ("3 Nb + Al -> Nb3Al", "J. Alloys Compd. 2006, core.ac.uk/download/226238748.pdf"),
        ("2 Nb + Al -> Nb2Al", "J. Alloys Compd. 2006, core.ac.uk/download/226238748.pdf"), ("5 Mo + 3 Si -> Mo5Si3", "10.3103/s1061386208010056"), ("W + C -> WC", "openalex W2384809210"),
        ("2 Sb + 3 Te -> Sb2Te3", "10.1038/ncomms5908"), ("4 Mn + 7 Si -> Mn4Si7", "10.1038/ncomms5908"), ("Ti + 2 Si -> TiSi2", "10.3390/nano11092279"), ("Mg + 2 B -> MgB2", "10.2172/3011758")]


def share(k, n):
    """Right answers with the 95 % range of the true share (Wilson)."""
    mid, half = (k + 1.92) / (n + 3.84), 1.96 * np.sqrt(k * (n - k) / n + .96) / (n + 3.84)
    return {"right": int(k), "of": int(n), "%": round(100 * float(k) / n, 2), "95 % range": [round(100 * float(mid - half), 1), round(100 * float(mid + half), 1)]}


def side(finder, text):
    """'2 Mg + Si' -> rows of the materials and their amounts (None if not given)."""
    parts = [re.match(r"(?:([\d.e+-]+) )?(\S+)$", p).groups() for p in text.split(" + ")]
    return [finder.row(f) for _, f in parts], [float(n) if n else None for n, _ in parts]


def reaction(finder, left, right):
    """Rows and amounts of a published reaction, balanced if the paper's amounts are not known. None if that is impossible."""
    try:
        (a, n), (b, m) = side(finder, left), side(finder, right)
    except ValueError:
        return None
    if None in n + m:
        both = finder.table.balance(a, b)
        if not both:
            return None
        n, m = both
    return a, b, np.array(n, float), np.array(m, float)


def fast_list(finder, name):
    out = []
    for r in json.loads((DATA / FAST[name]).read_text("utf8")):
        x = reaction(finder, r["left"], r["right"])
        if x:
            out.append((r, x))
    return out


def furnace_list(finder, name):
    if name != "development":
        L = json.loads((DATA / f"{name.replace(' ', '')}_furnace.json").read_text("utf8"))
        return [(r, reaction(finder, r["left"], r["right"])) for r in L]
    with open(DATA / "development_furnace.csv", encoding="utf8") as f:                  # those with an element could burn, papers only did not try
        return [(r, reaction(finder, r["from"], r["to"])) for r in csv.DictReader(f) if r["starts from an element"] == "0"]


def judge(finder, reactions):
    k = max(len(a) + len(b) for a, b, _, _ in reactions)
    rows, amount = np.zeros((len(reactions), k), int), np.zeros((len(reactions), k))
    for i, (a, b, n, m) in enumerate(reactions):
        rows[i, :len(a) + len(b)], amount[i, :len(a) + len(b)] = [*a, *b], [*-n, *m]
    return finder.judge(rows, amount)


def published():
    """Seconds or furnace, as papers found it."""
    f, out, total = Finder(), {}, np.zeros(4, int)
    itself, own_error, speed_error, gaps = [], [], [], []
    for name in FAST:
        L, S = fast_list(f, name), furnace_list(f, name)
        go = np.array([r["go"] == "yes" for r, _ in L])
        own, speed, sure = judge(f, [x for _, x in L])
        _, speed_, sure_ = judge(f, [x for _, x in S])
        quick, slow = speed < 2, speed_ == 2
        k = np.array([(quick & go).sum() + slow.sum(), go.sum() + len(S), (quick & go & sure).sum() + (slow & sure_).sum(), (go & sure).sum() + sure_.sum()])
        total += k
        out[name] = {"all": share(k[0], k[1]), "sure ones": share(k[2], k[3]), "fast": share((quick & go).sum(), go.sum()), "furnace": share(slow.sum(), len(S)),
                     "wrong": [f"{r['left']} -> {r['right']}" for (r, _), q, g in zip(L, quick, go) if g and not q]
                     + [f"{r.get('left', r.get('from'))} -> {r.get('right', r.get('to'))}" for (r, _), q in zip(S, slow) if not q],
                     "papers: does not burn": [{"reaction": f"{r['left']} -> {r['right']}", "finder": "SPF"[c], "sure": bool(s)} for (r, _), c, s, g in zip(L, speed, sure, go) if not g]}
        for (r, x), c, o, g in zip(L, speed, own, go):
            if name == "development" and r["itself"] in ("yes", "no", "preheat"):
                itself.append(((r["itself"] == "yes") == (c == 0), r["right"], r["itself"], "SPF"[c]))
            if r.get("own_temperature"):
                own_error.append((o / float(r["own_temperature"]) - 1, r["right"]))
            if r.get("speed_mm_s"):
                speed_error.append(np.log(front_speed(o)[0] / float(r["speed_mm_s"])))
            if g:                                                   # is the published product the most stable mixture, at room or its own temperature?
                y = Reaction(f.table, *x)
                gaps.append(min(gap(f.table, y, t) for t in (T0, .6 * min(o, 3500.), min(o, 3500.))))
    out["everything together"] = {"all": share(*total[:2]), "sure ones": share(*total[2:])}
    out["by itself, or only after preheating"] = share(sum(q[0] for q in itself), len(itself)) | {"wrong": [q[1:] for q in itself if not q[0]]}
    e = np.array([q[0] for q in own_error])
    out["own temperature against published values"] = {"values": len(e), "typical error %": round(100 * float(np.median(abs(e))), 1), "mean error %": round(100 * float(e.mean()), 1)}
    e = np.abs(speed_error)
    out["front speed (its scale was fitted on these)"] = {"values": len(e), "typical factor": round(float(np.exp(np.median(e))), 2), "factor that holds 80 %": round(float(np.exp(np.quantile(e, .8))), 2)}
    g = np.array(gaps)
    out["published product against the most stable mixture"] = {"reactions": len(g), "same": share((g < .02).sum(), len(g)), "within 5 kJ/mol of atoms": share((g < 5).sum(), len(g))}
    hard = [(q, f.equation(q), p) for q, p in HARD]
    out["mixtures with a fuel that papers could not burn without help"] = {
        "called 'by itself' all the same": [q for q, r, _ in hard if r.speed == "S"], "of": len(hard),
        "list": [{"reaction": q, "finder": r.speed, "sure": r.sure, "own temperature (K)": round(r.own), "paper": p} for q, r, p in hard]}
    return out


def gap(table, x, t):
    """Free energy (kJ per mol of atoms) of the products above the most stable mixture of the same atoms."""
    v = x.n_right @ table.comp[x.right]
    best = table.stable(v, t, 1.)
    g = lambda i, n: float(np.dot(n, table.gibbs(i, t)))
    return (g(np.array(x.right), x.n_right) - g(np.array(list(best)), np.array(list(best.values())))) / v.sum() / 1e3


WORKER = {}


def finder():
    return WORKER.setdefault("finder", None) or WORKER.__setitem__("finder", Finder()) or WORKER["finder"]


def spread(work, tasks, cores=4):
    """The tasks in turn to several processes, answers in the old order."""
    with ProcessPoolExecutor(min(cores, os.cpu_count() or 1)) as pool:
        return list(pool.map(work, tasks, chunksize=max(1, min(20, len(tasks) // 16))))


def offer(task):
    f = finder()
    a, b = task
    t, by = f.table, f.ash | {f.table.find(x) for x in ("C", "CO2", "Cr", "Fe", "Cu", "B", "Mg")}
    main = next((x for x in b if x not in by), b[0])
    out = {"product": f.name(main), "from": sorted(f.name(i) for i in a)}
    clock = time.perf_counter()
    try:
        routes = f.make(t.names[main], 1000)[0]
        out |= {"make": time.perf_counter() - clock, "sure": any(r.speed != "F" and r.sure for r in routes), "same mixture": any(set(map(int, r.reaction.left)) == set(a) for r in routes)}
        clock = time.perf_counter()
        found = f.start([t.names[i] for i in a], 1000)
        place = [i for i, r in enumerate(found) if main in map(int, r.reaction.right)]
        out |= {"start": time.perf_counter() - clock, "place": place[0] if place else None}
    except ValueError as e:
        out["left out"] = str(e)
    return out


def offered():
    """make(product) and start(starting materials) for all published fast reactions."""
    f = Finder()
    tasks = [(x[0], x[1]) for name in FAST for r, x in fast_list(f, name) if r["go"] == "yes" and max(x[0] + x[1]) < N]
    L = spread(offer, tasks)
    ok = [r for r in L if "left out" not in r]
    product = {r["product"]: r for r in L if "make" in r}
    m, s = [r["make"] for r in L if "make" in r], [r["start"] for r in ok]
    return {"reactions": len(L), "products": len(product), "a surely fast way is offered": share(sum(r["sure"] for r in product.values()), len(product)),
            "without one": sorted(p for p, r in product.items() if not r["sure"]), "the paper's own mixture is among the answers": share(sum(r["same mixture"] for r in L if "make" in r), len(m)),
            "from the paper's mixture to its product": share(sum(r["place"] is not None for r in ok), len(ok)), "in the first ten": sum(r["place"] is not None and r["place"] < 10 for r in ok), "first": sum(r["place"] == 0 for r in ok),
            "left out for safety": sorted({r["left out"] for r in L if "left out" in r}),
            "seconds": {"make, median": round(float(np.median(m)), 3), "make, longest": round(max(m), 2), "start, median": round(float(np.median(s)), 3), "start, longest": round(max(s), 2)}}


def possible():
    """The furnace recipes of both sealed lists: do they give off free energy at the usual temperature, and is the finder sure of it?"""
    f, drive, better, error = Finder(), [], [], []
    for name in ("sealed 1", "sealed 2"):
        for _, x in furnace_list(f, name):
            y, t = Reaction(f.table, *x), f.table
            hot = f.furnace_at(y)[0] + 273.15
            g = lambda i, n, leave: float(np.dot(n, t.gibbs(i, hot) + t.gas[i] * R * hot * np.log(leave)))
            atoms = float(y.n_right @ t.atoms[y.right])
            better.append((g(np.array(y.left), y.n_left, .2) - g(np.array(y.right), y.n_right, .01)) / atoms / 1e3)
            error.append(np.sqrt(((np.r_[y.n_left, y.n_right] * t.error[np.r_[y.left, y.right]])**2).sum()) / atoms / 1e3)
            drive.append(f.route(y).drive)
    drive, better, error = map(np.array, (drive, better, error))
    sure = abs(better) > 2 * error
    t, v = f.table, [(f.table.num["Tm"][i], q[1] + 273.15) for i, q in f.furnace.items()]
    tm, usual = np.array([q for q in v if np.isfinite(q[0]) and q[0] < 4500]).T
    miss = np.zeros(len(tm))                                        # the straight line, fitted without the fifth it is tried on
    order = np.random.default_rng(0).permutation(len(tm))
    for k in range(5):
        out, rest = order[k::5], np.setdiff1d(order, order[k::5])
        X, y = np.c_[np.ones(len(rest)), tm[rest]], usual[rest]
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        for _ in range(60):
            w = 1 / np.sqrt(1 + ((y - X @ c) / 100)**2)
            c = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        miss[out] = abs(np.clip(c[0] + c[1] * tm[out], 600, 1900) - usual[out])
    return {"called possible": share((drive > -1).sum(), len(drive)), "sure of the direction, and right": share((sure & (better > 0)).sum(), sure.sum()),
            "guess of the furnace temperature": {"products": len(tm), "typical miss (K)": round(float(np.median(miss))), "80 % within (K)": round(float(np.quantile(miss, .8)))}}


def long(i):
    f = finder()
    _, celsius, hours, _ = f.furnace[i]
    try:
        routes = f.make(f.table.names[i], 5)[0]
    except ValueError:
        return None
    r = next((r for r in routes if r.speed != "F" and r.sure and r.lasts >= r.own), None)
    out = {"product": f.name(i), "celsius": celsius, "hours": hours, "papers on burning": len(f.papers.get(i, []))}
    if r:
        t, x = f.table, r.reaction
        out |= {"reaction": x.text(f.name), "speed": r.speed, "gets hot (C)": round(r.own - 273), "solid by-product": any(not t.gas[k] for k in x.right[1:]), "needs gas": bool(t.gas[x.left].any())}
    return out


def days():
    """All products with a published furnace recipe: usual hours, and whether a fast way is sure."""
    L = [r for r in spread(long, sorted(finder().furnace)) if r]
    out = {"products with furnace recipes": len(L), "with a surely fast way": sum("reaction" in r for r in L)}
    for h, name in ((24, "a day or more"), (72, "three days or more"), (168, "a week or more")):
        slow = [r for r in L if (r["hours"] or 0) >= h]
        fast = [r for r in slow if "reaction" in r]
        out[f"usually {name}"] = {"products": len(slow), "surely fast way": len(fast), "without by-product or gas": sum(not r["solid by-product"] and not r["needs gas"] for r in fast),
                                  "burned in papers": sum(r["papers on burning"] > 0 for r in fast)}
    best = sorted((r for r in L if (r["hours"] or 0) >= 24 and "reaction" in r), key=lambda r: (-(r["papers on burning"] > 0), r["solid by-product"], r["needs gas"], -r["hours"], r["product"]))
    out["list"] = best
    return out


def ask(q):
    """One question to the Python finder, answered in the words of web/check.js."""
    f = finder()
    try:
        pellet, violent = None, 0
        if "make" in q:
            routes, violent = f.make(q["make"], q["top"])
        elif "start" in q:
            routes = f.start(q["start"], q["top"])
        else:
            routes = [f.equation(q["equation"])]
            if q.get("burn"):
                b = routes[0].simulate(start=q["burn"]["start"], diluent=q["burn"]["diluent"], radius=q["burn"]["radius"])
                pellet = {"burned": bool(b["burned"]), "speed": float(b["speed"]), "hottest": float(b["temperature"].max())}
        d = [f.describe(r, simulate=False) for r in routes]
        return {"violent": violent, "pellet": pellet, "routes": [
            {"text": x["reaction"], "speed": r.speed, "sure": bool(r.sure), "violent": bool(r.violent), "own": r.own, "start": r.start, "lasts": min(r.lasts, 1e9), "gap": r.gap, "drive": r.drive, "care": x["care"],
             "mix": x.get("mix (% by weight)"), "instead": x.get("may give instead", []), "papers": x["papers on fast synthesis"], "furnace": x.get("furnace"), "flash": x.get("flash heating")} for r, x in zip(routes, d)]}
    except ValueError as e:
        return {"error": str(e)}


def differences(q, a, b):
    """What is not the same in the answers of Python (a) and JavaScript (b)."""
    plain = lambda e: (e or "").replace("'", "")
    if "error" in a or "error" in b:
        return [] if plain(a.get("error")) == plain(b.get("error")) else [f"error: {a.get('error')} | {b.get('error')}"]
    out = [] if a["violent"] == b["violent"] else [f"violent: {a['violent']} | {b['violent']}"]
    if [r["text"] for r in a["routes"]] != [r["text"] for r in b["routes"]]:
        return out + ["other reactions: " + "; ".join(r["text"] for r in a["routes"]) + " | " + "; ".join(r["text"] for r in b["routes"])]
    for u, v in zip(a["routes"], b["routes"]):
        same = {k: u[k] == v[k] for k in ("speed", "sure", "violent", "care", "instead", "papers")}
        same |= {k: abs(u[k] - v[k]) < w for k, w in (("own", 1.5), ("start", 1), ("lasts", 30), ("gap", .02), ("drive", .02))}
        same["mix"] = (u["mix"] is None) == (v["mix"] is None) and (u["mix"] is None or all(abs(u["mix"][k] - w) < .1 for k, w in v["mix"]))
        same["furnace"] = u["furnace"] is None or abs(u["furnace"]["celsius"] - v["furnace"]["celsius"]) < 1 and u["furnace"]["hours"] == v["furnace"]["hours"] and abs(u["flash"]["celsius"] - v["flash"]["celsius"]) < 1.5
        out += [f"{k}: {u['text']}: {u[k]} | {v[k]}" for k, ok in same.items() if not ok]
    if a["pellet"]:
        u, v = a["pellet"], b["pellet"]
        if u["burned"] != v["burned"] or abs(u["hottest"] - v["hottest"]) > .01 * u["hottest"] or u["burned"] and abs(u["speed"] - v["speed"]) > .03 * v["speed"]:
            out.append(f"pellet: {u} | {v}")
    return out


def javascript(questions):
    """Answers of the JavaScript copy."""
    r = subprocess.run(["node", str(ROOT / "web" / "check.js")], input=json.dumps(questions), capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def questions(f, seed=5, share_of=1.):
    """Products, mixtures and reactions of all kinds, also nonsense."""
    rng, t = np.random.default_rng(seed), f.table
    n = lambda k: max(1, round(k * share_of))
    burnt = [x for name in FAST for r, x in fast_list(f, name) if r["go"] == "yes" and max(x[0] + x[1]) < N]
    text = lambda x: " + ".join(t.names[i] for i in x[0]) + " -> " + " + ".join(t.names[i] for i in x[1])
    pick = [t.names[i] for i in rng.choice([i for i in range(N) if f.product(i)], n(150), replace=False)] + [t.names[i] for i in rng.choice(sorted(f.furnace), n(110), replace=False)]
    pick += [t.names[i] for i in rng.choice(sorted(f.papers), n(90), replace=False)] + "LiNi0.8Co0.1Mn0.1O2 Ti0.5Zr0.5C Li6.4La3Zr1.4Ta0.6O12 NaN3 XyZ Ti( KMnO4 H2O PH3 AlP Cu2O FeS2 MgF2 NaCl".split()
    Q = [{"make": p, "top": int(rng.choice([4, 10]))} for p in pick]
    Q += [{"start": [t.names[i] for i in x[0]], "top": 10} for x in burnt[::round(4 / share_of)]] + [{"start": s, "top": 10} for s in (["Al", "Fe2O3"], ["Mg", "S"], ["Na", "Cl2"])]
    Q += [{"start": [t.names[i] for i in rng.choice(sorted(f.used), int(k), replace=False)], "top": 10} for k in rng.integers(1, 4, n(40))]
    return Q + [{"equation": text(x), "burn": {"start": float(rng.choice([298.15, 500, 800])), "diluent": float(rng.choice([0, .1, .3])), "radius": float(rng.choice([.003, .006, .015]))}} for x in burnt[1::round(2 / share_of)]]


def web():
    """The JavaScript copy has to give the same answers as the Python finder."""
    Q = questions(Finder())
    clock = time.perf_counter()
    J = javascript(Q)
    seconds, P = time.perf_counter() - clock, spread(ask, Q)
    wrong = [(q, d) for q, a, b in zip(Q, P, J["answers"]) for d in [differences(q, a, b)] if d]
    s = [a["seconds"] for a in J["answers"] if "seconds" in a]
    return {"questions": len(Q), "same answer": len(Q) - len(wrong), "reactions compared": sum(len(a.get("routes", [])) for a in P), "pellets compared": sum(bool(a.get("pellet")) for a in P), "different": wrong[:20],
            "JavaScript": {"table ready (s)": round(J["ready"], 2), "median answer (s)": round(float(np.median(s)), 3), "longest answer (s)": round(max(s), 2), "all questions (s)": round(seconds, 1)}}


N = len(np.load(ROOT / "models" / "reactions.npz")["names"])        # rows from here on are compositions added while reading the lists


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("published", "offered", "possible", "days", "web"))
    part = ap.parse_args().part
    OUT.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()
    result = globals()[part]()
    (OUT / f"{part}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    short = {k: v for k, v in result.items() if k != "list"}
    print(json.dumps(short, ensure_ascii=False, indent=1), f"\n{part}: {time.perf_counter() - clock:.0f} s")


if __name__ == "__main__":
    main()
