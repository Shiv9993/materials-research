"""Stiff and tough composites from other materials: does a planner that remembers earlier searches need less work than MIT's NMO?

    python benchmarks/new_materials.py nmo --materials 101 102 103 104          # MIT's NMO from scratch on materials nobody tuned on (needs a GPU)

A material is a set of constants drawn inside the ranges published by Li et al. (`matengine/composites/materials.py`). Numbers from 101
upwards are for the comparison only; development uses smaller ones.
"""
import argparse
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from composites import OUT, Direct, Lab, check, save_tracks, say, start  # noqa: E402
from matengine.composites.materials import random_material  # noqa: E402
from matengine.composites.planner import FULL, QUICK  # noqa: E402
from matengine.composites.stiffness import youngs_modulus  # noqa: E402

FOLDER = OUT / "new_materials"


def nmo(number, device, budget, hours):
    """One run of NMO on one material. The simulator is checked on the calibrated material first, then with the new constants."""
    from matengine.composites.nmo import nmo as search
    material, begin, last, tracks = random_material(number), time.time(), [time.time()], {}
    check(Lab(device).tester(FULL))
    lab, name = Lab(device, material), f"nmo {number}"
    check(lab.tester(QUICK), QUICK, material)

    def save():
        if tracks[name].curve:
            save_tracks(tracks, FOLDER / f"nmo_{number}.npz")

    def report(name, track):
        n = track.count(FULL)
        if n % 100 == 0:
            say(f"{name}: {n} simulations, hypervolume {track.curve[-1][3] / 1e15:.4f}e15, {(time.time() - begin) / 3600:.2f} h")
        if time.time() - last[0] > 600:
            last[0] = time.time()
            save()

    run = Direct(search(start(number), budget, seed=number, device=f"cuda:{device}"), lambda p: youngs_modulus(p, material))
    lab.race({name: run}, lambda n, t: tracks.setdefault(n, t) is None or t.count(FULL) >= budget or time.time() - begin > hours * 3600, report)
    save()
    say(f"{name} finished after {tracks[name].count(FULL)} simulations and {(time.time() - begin) / 3600:.2f} h, hypervolume {tracks[name].curve[-1][3] / 1e15:.4f}e15")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["nmo"])
    ap.add_argument("--materials", type=int, nargs="+", default=[101, 102, 103, 104])
    ap.add_argument("--budget", type=int, default=5000, help="full simulations per material")
    ap.add_argument("--hours", type=float, default=3.3, help="stop and save after this time")
    ap.add_argument("--gpus", type=int, default=2)
    a = ap.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    context = get_context("spawn")
    jobs = [context.Process(target=nmo, args=(m, i % a.gpus, a.budget, a.hours)) for i, m in enumerate(a.materials)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    sys.exit(any(j.exitcode for j in jobs))


if __name__ == "__main__":
    main()
