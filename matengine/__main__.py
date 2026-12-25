"""Command line: python -m matengine recipe CHA "C[N+](C)(C)C12CC3CC(CC(C3)C1)C2" """
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"
UNITS = {"cryst_temp": "°C", "cryst_time": "h"}
ABSENT = {"Si/Al": (390, "no Al"), "Al/P": (1.6, "no P"), "Si/Ge": (90, "no Ge"), "Si/B": (240, "no B")}   # the data set's code for "none"


def recipe(a):
    from .synthesis import RecipeModel, Recipes, Structures
    recipes, structures = Recipes.load(), Structures.load()
    zeolite, osda = structures.pair(a.zeolite, a.osda)
    model = RecipeModel.load(a.model, recipes, structures)
    prediction = model.predict_pairs(np.array([[zeolite, osda]]))[0]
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
          + (f"{seen} published recipes for this pair" if seen else "no published recipe for this pair, suggestions come from related materials"), file=sys.stderr)
    out = csv.writer(sys.stdout)
    out.writerow([f"{n} ({UNITS[n]})" if n in UNITS else n for n in recipes.names]
                 + ([] if a.sample else ["probability"]) + ["made for", "source"])
    for i, r in enumerate(rows):
        out.writerow([ABSENT[n][1] if n in ABSENT and v >= ABSENT[n][0] else f"{v:.4g}" for n, v in zip(recipes.names, recipes.raw[r])]
                     + ([] if a.sample else [f"{share[i]:.3f}"])
                     + [structures.zeolites[recipes.zeolite[r]], f"https://doi.org/{recipes.dois[recipes.doi[r]]}"])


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
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--model", default=MODELS / "recipes_all.npz")
    r.set_defaults(run=recipe)
    t = sub.add_parser("train", help="fit the recipe model on every published recipe (a few minutes on a laptop)")
    t.add_argument("--output", default=MODELS / "recipes_all.npz")
    t.set_defaults(run=train)
    a = ap.parse_args()
    try:
        a.run(a)
    except (KeyError, ValueError) as e:
        sys.exit(f"error: {e.args[0]}")


if __name__ == "__main__":
    main()
