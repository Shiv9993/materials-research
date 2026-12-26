"""Command line.

    python -m matengine recipe CHA "C[N+](C)(C)C12CC3CC(CC(C3)C1)C2"     synthesis recipes for a zeolite and a template
    python -m matengine next results.csv --maximise                      which experiment to run next
    python -m matengine route contacts.csv --prove                       shortest probe path through measured points
    python -m matengine composite --stiffness 0.8                        toughest known composite with at least this stiffness (GPa)
    python -m matengine design material.json                             stiff and tough composites of your own two materials
    python -m matengine react TiB2                                       ways to make a material, reactions that run in seconds first
    python -m matengine react from Ti Si C                               what these starting materials can turn into
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"
UNITS = {"cryst_temp": "°C", "cryst_time": "h"}
ABSENT = {"Si/Al": (390, "no Al"), "Al/P": (1.6, "no P"), "Si/Ge": (90, "no Ge"), "Si/B": (240, "no B")}   # the data set's code for "none"


def recipe(a):
    from .synthesis import RecipeModel, Recipes, Structures
    from .synthesis.ranges import answers, informed
    recipes, structures = Recipes.load(), Structures.load()
    zeolite, osda = structures.pair(a.zeolite, a.osda)
    model = RecipeModel.load(a.model, recipes, structures)
    prediction = informed(model.predict_pairs(np.array([[zeolite, osda]]))[0], recipes.raw)
    if a.sample:
        rows, share = prediction.sample(a.n, seed=a.seed), None
    else:                                                           # most probable distinct recipes
        first, share = {}, {}
        for r, p in zip(prediction.rows, prediction.p):
            key = recipes.raw[r].tobytes()
            first.setdefault(key, r)
            share[key] = share.get(key, 0) + p
        best = sorted(share, key=share.get, reverse=True)[:a.n]
        rows, share = [first[k] for k in best], [share[k] for k in best]
    seen = ((recipes.zeolite == zeolite) & (recipes.osda == osda)).sum()
    print(f"{a.zeolite} with {structures.osdas[osda]}: "
          + (f"{seen} published {'recipe' if seen == 1 else 'recipes'} for this pair" if seen else "no published recipe for this pair, suggestions come from related materials"), file=sys.stderr)
    known = answers(model.predict_pairs(np.array([[zeolite, osda]]), tilt=0)[0], recipes)
    for text, names in (("surely with", known["in"]), ("surely without", known["out"]), ("not sure about", [f"{n} ({100 * p:.0f} %)" for n, p in known["open"].items()])):
        if names:
            print(f"  {text} {', '.join(names)}", file=sys.stderr)
    show = lambda n, v: ABSENT[n][1] if n in ABSENT and v >= ABSENT[n][0] else f"{v:.4g}"
    out = csv.writer(sys.stdout)
    if a.ranges:
        out.writerow(["number"] + [f"{q} % {end}" for q in known["ranges"] for end in ("from", "to")])
        for j, n in enumerate(recipes.names):
            out.writerow([f"{n} ({UNITS[n]})" if n in UNITS else n] + [show(n, v) for r in known["ranges"].values() for v in r[j]])
        return
    out.writerow([f"{n} ({UNITS[n]})" if n in UNITS else n for n in recipes.names]
                 + ([] if a.sample else ["probability"]) + ["made for", "source"])
    for i, r in enumerate(rows):
        out.writerow([show(n, v) for n, v in zip(recipes.names, recipes.raw[r])]
                     + ([] if a.sample else [f"{share[i]:.3f}"])
                     + [structures.zeolites[recipes.zeolite[r]], f"https://doi.org/{recipes.dois[recipes.doi[r]]}"])


def table(path):
    """Column names and numbers of a CSV file; empty cells become NaN."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    if not rows:
        raise ValueError(f"{path} is empty")
    try:
        [float(c) for c in rows[0] if c.strip()]
        names = [f"column {i + 1}" for i in range(len(rows[0]))]
    except ValueError:
        names, rows = [c.strip() for c in rows[0]], rows[1:]
    if any(len(r) != len(names) for r in rows):
        raise ValueError(f"{path}: every row needs {len(names)} cells")
    try:
        return names, np.array([[float(c) if c.strip() else np.nan for c in r] for r in rows]).reshape(-1, len(names))
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def suggest(a):
    from .lab.experiments import ExperimentPlanner
    names, x = table(a.csv)
    if a.target is not None and a.target not in names:
        raise ValueError(f"no column named {a.target!r}; the columns are {', '.join(names)}")
    t = len(names) - 1 if a.target is None else names.index(a.target)
    inputs, y = np.delete(x, t, 1), x[:, t]
    done, todo = np.flatnonzero(np.isfinite(y)), np.isnan(y).sum()
    if len(done) < 2:
        raise ValueError(f"at least two rows need a value in {names[t]!r}")
    if not todo:
        raise ValueError(f"every row already has a value in {names[t]!r}; leave it empty for the candidates")
    planner = ExperimentPlanner(inputs, maximise=a.maximise, explore=a.explore)
    for i in done:
        planner.tell(i, y[i])
    best = y[done].max() if a.maximise else y[done].min()
    print(f"{len(done)} measured, {todo} candidates, best {names[t]} so far {best:.4g}", file=sys.stderr)
    out = csv.writer(sys.stdout)
    out.writerow(["row", *np.delete(names, t), f"expected {names[t]}", "uncertainty"])
    for _ in range(min(a.n, todo)):
        i = planner.ask()
        mean, sd = planner.predict()
        out.writerow([i + 1, *(f"{v:.6g}" for v in inputs[i]), f"{mean[i]:.4g}", f"{sd[i]:.2g}"])
        planner.tell(i, mean[i])                                    # assume the expected value, so that a batch spreads out


def path(a):
    from .lab import exact, route
    names, x = table(a.csv)
    if len(names) < 2 or not np.isfinite(x[:, :2]).all():
        raise ValueError("the first two columns must hold x and y of every point")
    if not 1 <= a.start <= len(x):
        raise ValueError(f"--start must be between 1 and {len(x)}")
    D = route.distances(x[:, :2])
    order, length = route.plan(D, a.start - 1)
    note = ""
    if a.prove and len(x) > 2:
        best = exact.optimum(D, length * (1 + 1e-9) + 1e-12, a.start - 1)
        note = f"; the shortest possible is {best:.6g} ({100 * max(length / best - 1, 0):.3f} % less)" if length > best * (1 + 1e-6) else "; proven shortest"
    print(f"{len(x)} points, path length {length:.6g}{note}", file=sys.stderr)
    out = csv.writer(sys.stdout)
    out.writerow(["row", *names])
    for i in order:
        out.writerow([i + 1, *(f"{v:.6g}" for v in x[i])])


def show(patterns, stiffness, toughness):
    for p, m, w in zip(patterns, stiffness, toughness):
        print(f"stiffness {m / 1e9:.3f} GPa, toughness {w / 1e6:.3f} MJ/m3, rigid fraction {p.mean():.2f}")
        print("\n".join("".join("##" if c else "  " for c in r) + "|" for r in p))


def composite(a):
    from .composites.designs import N, expand
    if a.simulate:
        from .composites.simulator import tensile_test, specimen
        from .composites.stiffness import youngs_modulus
        with open(a.simulate, newline="", encoding="utf-8-sig") as f:
            rows = [[c.strip() for c in r] for r in csv.reader(f) if r]
        if len(rows) != N or any(len(r) != N or set(r) - {"0", "1"} for r in rows):
            raise ValueError(f"{a.simulate} must hold {N} rows of {N} cells, 1 for rigid and 0 for soft")
        patterns = np.array(rows, np.uint8)[None]
        e, t = youngs_modulus(patterns), np.array([tensile_test(specimen(patterns[0]))[0]])
    else:
        with np.load(a.library) as f:
            patterns, e, t = expand(np.unpackbits(f["x"], axis=1)[:, :55]), f["stiffness"], f["toughness"]
        fits = np.flatnonzero((e >= (a.stiffness or 0) * 1e9) & (t >= (a.toughness or 0) * 1e6))
        if not len(fits):
            raise ValueError(f"no verified design is that stiff and tough; the library covers up to {e.max() / 1e9:.2f} GPa and {t.max() / 1e6:.2f} MJ/m3")
        by = e if a.toughness and not a.stiffness else t if a.stiffness and not a.toughness else e * t
        best = fits[np.argsort(-by[fits], kind="stable")[:a.n]]
        patterns, e, t = patterns[best], e[best], t[best]
    if a.save:
        np.savetxt(a.save, patterns[0], "%d", ",")
    show(patterns, e, t)


def design(a):
    from .composites.designs import expand
    from .composites.evolution import rank_and_crowding
    from .composites.experience import Experience, Recall
    from .composites.materials import read_material
    from .composites.planner import run
    material, unusual = read_material(a.material)
    if unusual:
        print(f"note: {', '.join(unusual)} outside the range of the materials the planner knows, so expect it to need more work", file=sys.stderr)

    def report(search, work):
        _, f = search.results
        print(f"work {work:.1f} of {a.work:g}: tested stiffness {f[-1, 0] / 1e9:.3f} GPa, toughness {f[-1, 1] / 1e6:.3f} MJ/m3", file=sys.stderr, flush=True)

    x, f = run(Recall(a.seed, Experience.load(), material=material), a.work, a.processes, report)
    best = np.flatnonzero(rank_and_crowding(f)[0] == 0)
    best = best[np.argsort(-f[best, 0])]
    patterns = expand(x[best])
    if a.save:
        folder = Path(a.save)
        folder.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(patterns, 1):
            np.savetxt(folder / f"design_{i}.csv", p, "%d", ",")
    show(patterns, *f[best].T)


def react(a):
    from .reactions import Finder
    words = a.what[1:] if a.what[0].lower() in ("make", "from") else a.what
    text, clock, violent = " ".join(a.what), time.perf_counter(), 0
    finder = Finder()
    if any(arrow in text for arrow in ("->", "→", "=")):
        routes = [finder.equation(text)]
    elif a.what[0].lower() == "from" or len(words) > 1:
        routes = finder.start([w.strip("+,") for w in words if w.strip("+,")], a.n)
    elif words:
        routes, violent = finder.make(words[0], a.n)
    else:
        raise ValueError("name a material, for example TiB2, or starting materials, for example: from Ti B")
    found = [finder.describe(r) for r in routes]
    if a.json:
        print(json.dumps(found, ensure_ascii=False, indent=1))
        return
    print(f"{len(found)} reaction{'' if len(found) == 1 else 's'}, answered in {time.perf_counter() - clock:.1f} s" + (f"; {violent} left out because they would be violent" if violent else ""), file=sys.stderr)
    for i, d in enumerate(found, 1):
        sure, celsius = "sure" if d["sure"] else "not sure", d["own temperature (K)"] - 273
        print(f"\n{i}. {d['reaction']}")
        if "furnace" not in d:
            v = d["front (mm/s)"]
            print(f"   {d['speed'].upper()} ({sure})" + (f", heat it to about {d['preheat to (K)'] - 273} °C first" if "preheat to (K)" in d else "")
                  + f". Gets about {celsius} °C hot; the front runs about {v[0]:g} mm/s ({v[1]:g} to {v[2]:g})")
            if "simulation" in d:
                b = d["simulation"]
                print("   Simulated pellet, 3 cm long: " + (f"done in {b['seconds for 3 cm']} s" if b["burns through"] else "the front dies out; preheat more or press a thicker pellet"))
            if "product survives up to (K)" in d:
                share = d["mix in ready-made product (%)"]
                print(f"   The product falls apart above {d['product survives up to (K)'] - 273} °C: " + (f"mix in {share} % ready-made product or salt to keep it cooler" if share else "it needs high gas pressure"))
        else:
            f = d["furnace"]
            print(f"   {d['speed'].upper()} ({sure}). Usual: {f['celsius']} °C for {f['hours']:g} h ({f['from']})")
            for q in d.get("published", []):
                print(f"   Published: {q['from']}, {q['celsius']} °C" + (f" for {q['hours']:g} h" if q["hours"] else "") + f", https://doi.org/{q['doi']}")
            print(f"   With a flash heater perhaps {d['flash heating']['seconds']:g} s at {d['flash heating']['celsius']} °C (rough guess)")
        if "mix (% by weight)" in d:
            print("   Mix by weight: " + ", ".join(f"{k} {v:g} %" for k, v in d["mix (% by weight)"].items()))
        for key, title in (("may give instead", "Competing products"), ("new composition, treated as a mixture of", "New composition, treated as a mixture of")):
            if key in d:
                print(f"   {title}: {', '.join(d[key])}")
        for q in d["papers on fast synthesis"]:
            print(f"   Fast synthesis of the product: {q['title'][:90]}, {q['link']}")
        for note in d["care"]:
            print(f"   ! {note}")


def train(a):
    from .synthesis import RecipeModel, Recipes, Structures
    recipes, structures = Recipes.load(), Structures.load()
    RecipeModel(recipes, structures).fit(np.arange(len(recipes)), verbose=True).save(a.output)


def main():
    ap = argparse.ArgumentParser(prog="matengine")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("recipe", help="suggest synthesis recipes for a zeolite and an organic template")
    r.add_argument("zeolite", help="three-letter framework code, e.g. CHA")
    r.add_argument("osda", help='SMILES of the template, or "OSDA-free"')
    r.add_argument("-n", type=int, default=10, help="number of recipes")
    r.add_argument("--sample", action="store_true", help="draw at random from the predicted distribution instead of listing the most likely")
    r.add_argument("--ranges", action="store_true", help="a range for every number instead of recipes: 90 or 99 of 100 published values lie inside")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--model", default=MODELS / "recipes_all.npz")
    r.set_defaults(run=recipe)
    e = sub.add_parser("next", help="choose the next experiments from a CSV of candidates, some of them measured")
    e.add_argument("csv", help="one row per candidate; the result column is empty where nothing was measured")
    e.add_argument("--target", help="name of the result column (default: the last one)")
    e.add_argument("--maximise", action="store_true", help="larger results are better (default: smaller)")
    e.add_argument("-n", type=int, default=1, help="number of experiments to suggest")
    e.add_argument("--explore", type=float, default=1.0, help="weight of the uncertainty; larger explores more")
    e.set_defaults(run=suggest)
    p = sub.add_parser("route", help="order the points of a CSV (x, y in the first two columns) into a short path")
    p.add_argument("csv")
    p.add_argument("--start", type=int, default=1, help="row to start from, counted from 1")
    p.add_argument("--prove", action="store_true", help="also compute the shortest possible length")
    p.set_defaults(run=path)
    c = sub.add_parser("composite", help="look up the best simulated stiff and tough patterns, or simulate your own")
    c.add_argument("--stiffness", type=float, help="smallest acceptable Young's modulus in GPa")
    c.add_argument("--toughness", type=float, help="smallest acceptable toughness in MJ/m3")
    c.add_argument("-n", type=int, default=1, help="number of designs to show")
    c.add_argument("--save", help="write the first pattern as a CSV of 20 x 20 cells, 1 rigid and 0 soft")
    c.add_argument("--simulate", metavar="CSV", help="simulate the pattern in this file instead (about 20 s)")
    c.add_argument("--library", default=MODELS / "composites.npz")
    c.set_defaults(run=composite)
    d = sub.add_parser("design", help="search stiff and tough patterns for two materials of your own")
    d.add_argument("material", help="JSON file with constants in SI units, each for soft, rigid and interface; {} is the calibrated material")
    d.add_argument("--work", type=float, default=10, help="simulation work to spend, in full simulations (each takes one core about 20 s)")
    d.add_argument("--save", metavar="FOLDER", help="write every pattern found as a CSV of 20 x 20 cells, 1 rigid and 0 soft")
    d.add_argument("--processes", type=int, default=os.cpu_count(), help="simulations side by side")
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(run=design)
    q = sub.add_parser("react", help="find reactions that make a material, or that start from given ones, fastest first")
    q.add_argument("what", nargs="+", help='a material (TiB2), starting materials (from Ti Si C), or a reaction ("Ti + 2 B -> TiB2")')
    q.add_argument("-n", type=int, default=5, help="number of reactions")
    q.add_argument("--json", action="store_true", help="print everything as JSON")
    q.set_defaults(run=react)
    t = sub.add_parser("train", help="fit the recipe model on every published recipe (a few minutes on a laptop)")
    t.add_argument("--output", default=MODELS / "recipes_all.npz")
    t.set_defaults(run=train)
    a = ap.parse_args()
    try:
        a.run(a)
        sys.stdout.flush()
    except BrokenPipeError:                                         # the reader, for example `head`, has seen enough
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (KeyError, ValueError, OSError) as e:
        sys.exit(f"error: {e if isinstance(e, OSError) else e.args[0]}")


if __name__ == "__main__":
    main()
