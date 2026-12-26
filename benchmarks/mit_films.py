"""Contact poses on MIT's real films: their published network against ours.

    python benchmarks/mit_films.py network IMAGES WEIGHTS   # needs PyTorch; 1,000 films, 3 contacts each, about two minutes
    python benchmarks/mit_films.py ours IMAGES              # all 10,000 films
    python benchmarks/mit_films.py check IMAGES WEIGHTS REPOSITORY   # our faster copy of their network against their own code, two minutes

IMAGES is augmented_dataset_fastSAM.pkl (https://osf.io/download/c6xtg), WEIGHTS is SDCNN_weights_compressed.pth (https://osf.io/download/npcuh),
both from the authors of arXiv:2411.09892; REPOSITORY is a clone of github.com/PV-Lab/SDCNN. The images are outlines of real drop-cast films,
200 x 200 pixels of 0.117 mm, turned and stretched by the authors. 70 % of them were used to train the network, which can only help it. A
contact is valid if all pixels under the probe lie on the film, as in the paper. Both files are read without running code from them.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matengine.lab import contacts  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "lab" / "mit_films.json"
MM, PROBE = 0.117, 4.5 / 0.117                                      # mm per pixel and probe length in pixels, from their training script
FILMS = 1000


def load(path):
    """The film images. Anything but plain number arrays in the file is refused."""
    from joblib.numpy_pickle import NumpyUnpickler

    class Safe(NumpyUnpickler):
        def find_class(self, module, name):
            if (module, name) not in {("joblib.numpy_pickle", "NumpyArrayWrapper"), ("numpy", "ndarray"), ("numpy", "dtype")}:
                raise ValueError(f"unexpected content: {module}.{name}")
            return super().find_class(module, name)

    with open(path, "rb") as f:
        return np.asarray(Safe(str(path), f, ensure_native_byte_order=True).load())


def sample(n):
    return np.sort(np.random.default_rng(0).choice(n, FILMS, replace=False))


def off_film(mask, pose):
    """Share of the probe that hangs over the edge, 0 for a valid contact."""
    r, c = contacts.touched_pixels(pose, PROBE)
    good = (r >= 0) & (c >= 0) & (r < mask.shape[0]) & (c < mask.shape[1])
    return 1 - mask[r[good], c[good]].sum() / max(len(r), 1)


def interval(ok):
    """95 % interval of a share, films drawn again with replacement."""
    ok = np.asarray(ok, float)
    pick = np.random.default_rng(0).integers(0, len(ok), (4000, len(ok)))
    return [round(100 * float(q), 2) for q in np.percentile(ok[pick].mean(1), [2.5, 97.5])]


def layers(weights):
    """Their network as in sdcnn.py, in two parts: everything before the dropout, and the rest. Its example runs four copies of a film through
    the network with batch normalisation and dropout in training mode; four equal copies share one mean and variance, so with own=True each
    film is normalised by itself, and only the part after the dropout has to be repeated."""
    import torch
    import torch.nn.functional as F
    w = {k: v.float() for k, v in torch.load(weights, map_location="cpu", weights_only=True, mmap=True).items()}

    def norm(x, name, own):
        if own:
            mean, var = x.mean((2, 3), keepdim=True), x.var((2, 3), keepdim=True, unbiased=False)
        else:
            mean, var = w[name + ".running_mean"][None, :, None, None], w[name + ".running_var"][None, :, None, None]
        return (x - mean) / torch.sqrt(var + 1e-5) * w[name + ".weight"][None, :, None, None] + w[name + ".bias"][None, :, None, None]

    def body(x, own):
        x = F.max_pool2d(F.relu(norm(F.conv2d(x, w["conv1.weight"], w["conv1.bias"], padding=1), "bn1", own)), 2)
        a = F.relu(F.conv2d(x, w["attention.attention.0.weight"], w["attention.attention.0.bias"]))
        x = x * torch.sigmoid(F.conv2d(a, w["attention.attention.2.weight"], w["attention.attention.2.bias"]))
        x = F.max_pool2d(F.relu(norm(F.conv2d(x, w["conv2.weight"], w["conv2.bias"], padding=1), "bn2", own)), 2)
        return F.relu(F.linear(x.flatten(1), w["fc1.weight"], w["fc1.bias"]))

    def head(x):
        return F.linear(F.relu(F.linear(x, w["fc2.weight"], w["fc2.bias"])), w["fc3.weight"], w["fc3.bias"])
    return body, head


def prepared(films):
    """Film images as their code hands them to the network: the edge taken off by ten pixels."""
    import cv2
    import torch
    return torch.from_numpy(np.stack([cv2.erode(f.astype(np.float32), np.ones((10, 10), np.uint8)) for f in films]))[:, None]


def network(images, weights, batch=20):
    """Contacts of their network in four settings, the first as in their example."""
    import torch
    import torch.nn.functional as F
    body, head = layers(weights)
    a = load(images)
    pick, rng = sample(len(a)), np.random.default_rng(1)
    torch.manual_seed(0)
    settings = {"as in their example": (True, True, True), "their example without random choice": (True, True, False),
                "grey values as in training, stored averages": (False, False, False), "outline, stored averages": (True, False, False)}
    poses, seconds = {k: [] for k in settings}, {}
    with torch.no_grad():
        for name, (outline, own, repeat) in settings.items():
            t = time.perf_counter()
            for s in range(0, FILMS, batch):
                x = body(prepared([a[j] > 0 if outline else a[j] for j in pick[s:s + batch]]), own)
                if repeat:
                    out = torch.stack([head(F.dropout(x, 0.5)) for _ in range(4)], 1).numpy()       # film, copy, output
                    for o in out:
                        copy, k = rng.choice(4, 3, replace=False), rng.choice(3, 3, replace=False)
                        poses[name].append(np.c_[o[copy, 2 * k], o[copy, 2 * k + 1], o[copy, 6 + k] / 3])
                else:
                    o = head(x).numpy()
                    poses[name] += list(np.stack([o[:, 0:6:2], o[:, 1:6:2], o[:, 6:] / 3], -1))
            seconds[name] = (time.perf_counter() - t) / FILMS
    out = {}
    for name, p in poses.items():
        over = np.array([[off_film(a[j] > 0, q) for q in f] for j, f in zip(pick, p)])
        out[name] = {"films": FILMS, "contacts": over.size, "valid contacts %": round(100 * float((over == 0).mean()), 2),
                     "interval_95": interval((over == 0).mean(1)), "films with three valid contacts %": round(100 * float((over == 0).all(1).mean()), 2),
                     "share of the probe off the film, worst contact %": round(100 * float(over.max()), 1), "milliseconds per film": round(1e3 * seconds[name], 1)}
    return out


def check(images, weights, repository, few=24, some=100):
    """Their own class with the same films: how far are our outputs from theirs? And how good is their predictPoses, unchanged?"""
    import torch
    sys.path.insert(0, str(repository))
    import sdcnn
    torch.manual_seed(0)
    np.random.seed(0)
    a = load(images)
    pick = sample(len(a))
    x = prepared([a[j] > 0 for j in pick[::FILMS // few][:few]])
    with torch.no_grad():
        body, head = layers(weights)
        mine = {own: head(body(x, own)) for own in (True, False)}
        del body, head                                              # two copies of the weights would not fit into 15 GB
        net = sdcnn.loadNetwork(Path(weights).name, folder=f"{Path(weights).parent}/", device="cpu")
        t = time.perf_counter()
        films = pick[::FILMS // some][:some]
        poses = sdcnn.predictPoses([(a[j] > 0).astype(np.float32) for j in films], net, augment=True)
        t = time.perf_counter() - t
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True, mmap=True))      # training mode moved the stored averages
        net.eval()
        theirs = {False: net(x)}
        net.bn1.train()
        net.bn2.train()
        theirs[True] = torch.cat([net(q[None].repeat(4, 1, 1, 1))[:1] for q in x])
    ok = np.array([[off_film(a[j] > 0, p) == 0 for p in f] for j, f in zip(films, poses)])
    return {"films": len(x), "largest difference of the outputs (pixels or degrees)": float(max(abs(mine[k] - theirs[k]).max() for k in mine)),
            "largest output": round(float(max(abs(v).max() for v in theirs.values())), 1),
            "their unchanged predictPoses": {"films": len(ok), "contacts": ok.size, "valid contacts": int(ok.sum()), "valid contacts %": round(100 * float(ok.mean()), 2),
                                             "interval_95": interval(ok.mean(1)), "films with three valid contacts": int(ok.all(1).sum()), "milliseconds per film": round(1e3 * t / len(ok))}}


def _ours(job):
    out = []
    for grey in job:
        mask = grey > 0
        t = time.perf_counter()
        poses, clear = contacts.contact_poses(mask, MM)
        t = time.perf_counter() - t
        out.append((len(poses), sum(off_film(mask, p) == 0 for p in poses), clear.min() if len(clear) else 0, np.ptp(poses[:, 2]) if len(poses) else 0, t))
    return out


def ours(images):
    a = load(images)
    contacts.contact_poses(a[0] > 0, MM)                            # compile once, then share the compiled code
    with ProcessPoolExecutor(4) as pool:
        rows = np.array([r for part in pool.map(_ours, np.array_split(a, 100)) for r in part])
    def score(r):
        return {"films": len(r), "contacts": int(r[:, 0].sum()), "valid contacts": int(r[:, 1].sum()), "valid contacts %": round(100 * float(r[:, 1].sum() / r[:, 0].sum()), 2),
                "films with three valid contacts": int((r[:, 1] == 3).sum()), "films with three valid contacts %": round(100 * float((r[:, 1] == 3).mean()), 2),
                "smallest distance to the edge mm": round(float(r[:, 2].min()), 3), "median distance to the edge mm": round(float(np.median(r[:, 2])), 3),
                "median difference between the yaws, degrees": round(float(np.median(r[:, 3])), 1), "milliseconds per film": round(1e3 * float(np.median(r[:, 4])), 1)}
    return {"all films": score(rows), "the films the network was tested on": score(rows[sample(len(a))])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["network", "ours", "check"])
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args()
    result = {"network": network, "ours": ours, "check": check}[a.what](*a.files)
    everything = json.loads(OUT.read_text()) if OUT.exists() else {}
    everything[a.what] = result
    OUT.write_text(json.dumps(everything, indent=1) + "\n")
    print(json.dumps(result, indent=1))
