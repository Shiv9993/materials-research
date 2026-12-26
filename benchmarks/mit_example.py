"""Contact poses on the authors' own example: 36 film shapes with the three contacts per shape that their network proposes.

    python benchmarks/mit_example.py                                          # score both methods, then 10,800 of our contacts on random shapes
    python benchmarks/mit_example.py --picture SDCNN_predicted_poses.png      # first read their contacts from their picture again

This needs neither the network nor its weights (mit_films.py runs those): the repository PV-Lab/SDCNN shows its answers in
data/SDCNN_predicted_poses.png. The shapes
follow the authors' formula (utils.generateShapes) up to one random phase each. Phases and contacts are found by redrawing the picture until
it matches; what is left are the smoothed edges. A contact is valid if all pixels under the probe lie on the film, as in the paper.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matengine.lab import contacts  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "lab" / "mit_example.json"
MM, PROBE = 0.081, 4.5 / 0.081                                      # mm per pixel and probe length in pixels, from their notebook
SCALE, PITCH, CORNER = 2.245, 492.35, (382.0, 383.0)                # picture: dots per image pixel, distance and first centre of the panels


def shape(i, j, phase, n=200, radius=45, grid=6):
    """Column i (sharper corners) and row j (less convex) of the example."""
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    a, p = np.arctan2(y, x), 2 + 98 * 0.03 * i * i / (grid - 1)
    r = radius / (n / 2) * (np.abs(np.cos(a)) ** p + np.abs(np.sin(a)) ** p) ** (-1 / p)
    return np.hypot(x, y) <= r * (1 + 0.4 * 0.15 * j * j / (grid - 1) * np.sin(8 * a + phase))


def distance(pose, rows, cols, reach=5):
    """Distance of image points to the line their code draws for a contact (x, y, yaw), as far as `reach` pixels."""
    r, c = contacts.touched_pixels(pose, PROBE)
    d = np.full(rows.shape, np.inf)
    for x0, y0, x1, y1 in zip(c, r, c[1:], r[1:]):
        near = tuple(slice(max(0, int(2 * (min(a, b) - reach))), max(0, int(2 * (max(a, b) + reach + 1)))) for a, b in ((y0, y1), (x0, x1)))
        x, y = cols[near], rows[near]                               # two points per pixel
        u = np.clip(((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1)
        d[near] = np.minimum(d[near], np.hypot(x - x0 - u * (x1 - x0), y - y0 - u * (y1 - y0)))
    return d


def read(job):
    """Phase and contacts of one panel of the picture."""
    from scipy.ndimage import map_coordinates
    from scipy.signal import fftconvolve
    picture, i, j = job
    g = np.arange(400) / 2 - 0.25
    rows, cols = np.meshgrid(g, g, indexing="ij")
    seen = map_coordinates(picture, [CORNER[0] + PITCH * j + (rows - 99.5) * SCALE, CORNER[1] + PITCH * i + (cols - 99.5) * SCALE], order=1, cval=1)
    dark = seen < 0.5
    big = lambda phase: np.kron(shape(i, j, phase), np.ones((2, 2), bool))
    phase = min(np.linspace(0, 2 * np.pi, 361)[:-1], key=lambda p: (big(p) & ~dark).sum() + 3 * (dark & ~big(p)).sum())
    film = big(phase)
    # white lines 1.86 pixels to each side with a dark edge up to 3.71 pixels: first by correlation, then by comparing the whole drawing
    yaws, maps = np.arange(-20, 75), []
    for yaw in np.radians(-yaws):
        line, edge, u = np.zeros((141, 141)), np.zeros((141, 141)), np.linspace(-0.48, 0.48, 230) * PROBE * 2
        for kernel, sides in ((line, (-1.6, 0, 1.6)), (edge, (-5.5, 5.5))):
            for w in sides:
                np.add.at(kernel, (np.rint(70 + u * np.sin(yaw) + w * np.cos(yaw)).astype(int), np.rint(70 + u * np.cos(yaw) - w * np.sin(yaw)).astype(int)), 1)
        maps.append(fftconvolve(~dark, line[::-1, ::-1] / line.sum() - edge[::-1, ::-1] / edge.sum(), "same"))
    maps, first = np.array(maps), []
    a, r, c = np.ogrid[:len(yaws), :400, :400]
    for _ in range(12):
        k, y, x = np.unravel_index(np.argmax(maps), maps.shape)
        first.append((g[x], g[y], float(yaws[k])))
        maps[(np.abs(yaws[a] - yaws[k]) < 4) & (np.hypot(g[r] - g[y], g[c] - g[x]) < 5)] = -9

    def misfit(lines):
        d = np.min(lines, 0)
        return np.abs(np.where(d <= 4.1667 / SCALE, 1, np.where(d <= 8.3333 / SCALE, 0.1, ~film)) - seen).sum() / 4

    lines = [distance(p, rows, cols) for p in first]
    error, best = min((misfit([lines[k] for k in some]), some) for some in itertools.combinations(range(12), 3))
    poses, lines = [first[k] for k in best], [lines[k] for k in best]
    for step in ((1, 1, 1), (0.5, 0.5, 0.5), (1, 1, 2), (0.5, 0.5, 0.25)):
        better = True
        while better:
            better = False
            for k, move in itertools.product(range(3), itertools.product((-1, 0, 1), repeat=3)):
                pose = tuple(p + m * s for p, m, s in zip(poses[k], move, step))
                trial = lines[:k] + [distance(pose, rows, cols)] + lines[k + 1:]
                if misfit(trial) < error - 1e-9:
                    error, poses, lines, better = misfit(trial), poses[:k] + [pose] + poses[k + 1:], trial, True
    return {"column": i, "row": j, "phase": round(float(phase), 4), "misfit in pixels": round(float(error)), "contacts of the network": [[round(float(v), 2) for v in p] for p in poses]}


def segment(pose):
    d = PROBE / 2 * np.array([np.cos(np.radians(pose[2])), -np.sin(np.radians(pose[2]))])
    return np.r_[pose[:2] - d, pose[:2] + d]


def score(panels, key):
    outside, crossing, near = [], 0, []
    for p in panels:
        film, lines = shape(p["column"], p["row"], p["phase"]), np.array([segment(np.array(c)) for c in p[key]])
        for c in p[key]:
            r, k = contacts.touched_pixels(c, PROBE)
            outside.append(int((~film[r, k]).sum()))
        crossing += sum(contacts._segment_distance(lines[a], lines[b]) == 0 for a, b in ((0, 1), (0, 2), (1, 2)))
        points = np.argwhere(film)[:, ::-1].astype(float)
        near.append(contacts._covers(lines, points, 0.6 / MM).any(0).mean())
    outside = np.array(outside)
    return {"contacts": len(outside), "invalid": int((outside > 0).sum()), "invalid by more than two pixels": int((outside > 2).sum()),
            "pairs that cross": int(crossing), "share of the film within 0.6 mm of a contact": round(float(np.mean(near)), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picture", help="data/SDCNN_predicted_poses.png of the repository PV-Lab/SDCNN")
    ap.add_argument("--more", type=int, default=100, help="random versions of each of the 36 shapes for our method")
    a = ap.parse_args()
    if a.picture:
        from concurrent.futures import ProcessPoolExecutor

        from PIL import Image
        picture = np.array(Image.open(a.picture).convert("L")) / 255
        with ProcessPoolExecutor() as pool:
            panels = list(pool.map(read, [(picture, i, j) for j in range(6) for i in range(6)]))
    else:
        panels = json.loads(OUT.read_text())["panels"]
    for p in panels:
        p["our contacts"] = contacts.contact_poses(shape(p["column"], p["row"], p["phase"]), MM)[0].round(2).tolist()
    rng, films, bad, n = np.random.default_rng(5), 0, 0, 0
    for i, j in list(itertools.product(range(6), range(6))) * a.more:
        film = shape(i, j, rng.uniform(0, 2 * np.pi))
        poses = contacts.contact_poses(film, MM)[0]
        films, n, bad = films + 1, n + len(poses), bad + sum(not contacts.is_valid(film, q, PROBE) for q in poses)
    out = {"MIT's network": score(panels, "contacts of the network"), "ours": score(panels, "our contacts"),
           "ours on random versions of the shapes": {"films": films, "contacts": n, "invalid": bad}}
    OUT.write_text(json.dumps({**out, "panels": panels}, indent=None).replace('{"column"', '\n{"column"') + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
