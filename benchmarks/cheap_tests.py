"""Which cheap fracture test can a search trust? Runs on a CPU in a few minutes and writes results/composites/cheap_tests.json.

Two groups of designs: 24 that an evolutionary search found best on a mirrored half specimen (`mirror_designs.npz`, 700 tests, seed 200),
and 24 random ones. A test is trustworthy if the full test agrees with it equally well on both. The mirrored specimen fails: the search
found designs that profit from its two forced, symmetric cracks.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matengine.composites.designs import expand, random_designs  # noqa: E402
from matengine.composites.simulator import VOID, S, Material, specimen, tensile_test, upsample  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "composites"
TESTS = {                                                           # rows, columns, strain per second, mirrored
    "full": (160, 200, 20, False),
    "full size, 20 x faster": (160, 200, 400, False),
    "mirrored half, 20 x faster": (80, 200, 400, True),
    "half height, 20 x faster": (80, 200, 400, False),
    "60 % width, 20 x faster": (160, 120, 400, False),
    "40 % width, 80 x faster (used by the planner)": (160, 80, 1600, False),
}


def build(pattern, rows, cols, mirrored):
    if mirrored:                                                    # upper half on its symmetry plane, the first row lies between two tiles
        m = np.tile(np.roll(upsample(pattern), 1, 0), (-(-rows // S), -(-cols // S)))[:rows, :cols].copy()
        m[0, :S] = VOID
        return m
    return specimen(pattern)[80 - rows // 2:80 + rows // 2, :cols]


def simulate(job):
    name, bits = job
    rows, cols, rate, mirrored = TESTS[name]
    toughness, _, _, _, steps = tensile_test(build(expand(bits), rows, cols, mirrored), replace(Material(), rate=float(rate)), every=max(4, 2 * round(2000 / rate)))
    return toughness, steps * rows * cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    found = np.unpackbits(np.load(OUT / "mirror_designs.npz")["x"], axis=1)[:, :55]
    x = np.concatenate([found, random_designs(24, np.random.default_rng(1))])
    groups = {"found on the mirrored specimen": slice(0, len(found)), "random": slice(len(found), None)}
    out, full = {}, None
    with ProcessPoolExecutor(a.workers) as pool:
        for name in TESTS:
            start = time.time()
            r = np.array(list(pool.map(simulate, [(name, b) for b in x])))
            y = np.log(r[:, 0])
            if full is None:
                full, cost = y, r[:, 1].mean()
                continue
            row = {"cost, share of a full test": round(float(r[:, 1].mean() / cost), 4), "correlation with the full test": round(float(np.corrcoef(y, full)[0, 1]), 3)}
            for g, part in groups.items():
                ratio = full[part] - y[part]
                row[g] = {"full test / this test": round(float(np.exp(ratio.mean())), 2), "spread of the log ratio": round(float(ratio.std(ddof=1)), 3),
                          "correlation": round(float(np.corrcoef(y[part], full[part])[0, 1]), 3)}
            out[name] = row
            print(name, json.dumps(row), f"{time.time() - start:.0f} s", flush=True)
    (OUT / "cheap_tests.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
