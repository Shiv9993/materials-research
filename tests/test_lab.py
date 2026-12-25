"""Self-driving-lab parts: routes, proof of optimality, contact placement, experiment planning."""
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from matengine.lab import contacts, exact, route
from matengine.lab.experiments import ExperimentPlanner


ROOT = Path(__file__).resolve().parents[1]


def brute_force(D, start):
    rest = [i for i in range(len(D)) if i != start]
    return min(route.path_length(D, np.array((start, *p))) for p in permutations(rest))


def test_route_and_proof_match_brute_force():
    rng = np.random.default_rng(0)
    for n in [2, 3, 4, 5, 6, 7] * 5:
        D = route.distances(rng.random((n, 2)) * 10)
        start = int(rng.integers(n))
        order, length = route.plan(D, start, check=True)            # check=True recomputes the gain of every move
        assert order[0] == start and sorted(order) == list(range(n))
        assert length == pytest.approx(route.path_length(D, order)) == pytest.approx(brute_force(D, start))
        if n > 2:
            assert exact.optimum(D, 1.3 * length, start) == pytest.approx(length)


def test_route_beats_the_greedy_planners():
    rng = np.random.default_rng(1)
    for _ in range(5):
        D = route.distances(rng.random((60, 2)))
        order, length = route.plan(D)
        assert sorted(order) == list(range(60))
        assert length < route.noisy_greedy(D, generations=200)[1] <= route.greedy(D)[1] + 1e-12
        assert exact.optimum(D, length) <= length + 1e-9


def test_route_handles_repeated_points():
    p = np.repeat(np.random.default_rng(2).random((8, 2)), 3, axis=0)
    order, _ = route.plan(route.distances(p))
    assert sorted(order) == list(range(24))


def disc(radius, n=120):
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    return np.hypot(x, y) <= radius


def test_contacts_are_inside_the_film_and_apart():
    mask = disc(45)
    poses, clearance = contacts.contact_poses(mask, 0.081)
    assert len(poses) == 3 and (clearance >= 0.4 - 1e-6).all()
    assert all(contacts.is_valid(mask, p, 4.5 / 0.081) for p in poses)
    half = 4.5 / 0.081 / 2
    ends = [np.array([x - half * np.cos(np.radians(a)), y + half * np.sin(np.radians(a)), x + half * np.cos(np.radians(a)),
                      y - half * np.sin(np.radians(a))]) for x, y, a in poses]
    for i in range(3):
        for j in range(i):
            assert contacts._segment_distance(ends[i], ends[j]) * 0.081 >= 0.4 - 1e-6


def test_every_contact_is_valid_on_the_authors_example_shapes(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "benchmarks")
    import mit_example
    saved = json.loads(mit_example.OUT.read_text())
    panels = [p for p in saved["panels"] if p["row"] in (0, 5)]
    for p in panels:                                                # from round to star-shaped
        film = mit_example.shape(p["column"], p["row"], p["phase"])
        poses, _ = contacts.contact_poses(film, mit_example.MM)
        assert len(poses) == 3 and all(contacts.is_valid(film, q, mit_example.PROBE) for q in poses)
    assert mit_example.score(saved["panels"], "contacts of the network") == saved["MIT's network"]


def test_no_contact_is_invented_when_the_probe_does_not_fit():
    poses, clearance = contacts.contact_poses(disc(20), 0.081)
    assert poses.shape == (0, 3) and len(clearance) == 0
    assert len(contacts.contact_poses(np.zeros((50, 50), bool), 0.081)[0]) == 0
    with pytest.raises(ValueError):
        contacts.contact_poses(np.zeros(5), 0.081)


def test_planner_prediction_matches_a_textbook_gaussian_process():
    """With one hyperparameter setting the planner must equal kriging with an unknown mean, computed directly."""
    rng = np.random.default_rng(3)
    x = rng.random((30, 3))
    y = np.sin(4 * x[:, 0]) + x[:, 1]
    p = ExperimentPlanner(x, settings=1)
    seen = [3, 17, 8, 25, 11, 0]
    for i in seen:
        p.tell(i, y[i])
    z = p.z[0].astype(float)
    r = np.sqrt(((z[:, None] - z[None]) ** 2).sum(-1))
    K = (1 + 5 ** 0.5 * r + 5 / 3 * r ** 2) * np.exp(-5 ** 0.5 * r)
    inv = np.linalg.inv(K[np.ix_(seen, seen)] + p.noise[0] * np.eye(len(seen)))
    mean = inv.sum(0) @ y[seen] / inv.sum()
    assert p.predict()[0] == pytest.approx(mean + K[:, seen] @ inv @ (y[seen] - mean), abs=1e-3)


def test_planner_finds_the_best_and_never_repeats():
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 15), np.linspace(0, 1, 15)), -1).reshape(-1, 2)
    value = -((grid - [0.3, 0.7]) ** 2).sum(1)
    p = ExperimentPlanner(grid, maximise=True)
    chosen = [0, 200]
    for i in chosen:
        p.tell(i, value[i])
    while len(chosen) < 25:
        i = p.ask()
        assert i not in chosen
        p.tell(i, value[i])
        chosen.append(i)
    assert value.argmax() in chosen
    with pytest.raises(ValueError):
        p.tell(1, np.nan)


def test_our_copy_of_mits_planner_reproduces_their_own_saved_run():
    """The benchmark re-implements MIT's Gaussian process. The variant they published a run for must find top materials equally fast."""
    with np.load(ROOT / "results/lab/mit_gp_check.npz") as f, np.load(ROOT / "data/experiments/mit_gp_crossed_barrel.npz") as g:
        ours, theirs = f["found"].astype(float), g["found"].astype(float)
    for n in range(20, ours.shape[1] + 1, 20):
        a, b = ours[:, n - 1], theirs[:, n - 1]
        error = np.hypot(a.std() / len(a) ** 0.5, b.std() / len(b) ** 0.5)
        assert abs(a.mean() - b.mean()) < 3 * error + 0.3, f"after {n} experiments: {a.mean():.1f} against {b.mean():.1f}"
