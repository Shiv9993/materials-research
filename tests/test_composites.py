"""Composite simulator, stiffness solver and search."""
import dataclasses

import numpy as np
import pytest

from matengine.composites import designs, evolution, simulator
from matengine.composites.stiffness import youngs_modulus


def test_design_space():
    rng = np.random.default_rng(0)
    x = designs.random_designs(50, rng)
    p = designs.expand(x)
    assert designs.K == 55 and designs.valid(x).all()
    for q in (p[:, ::-1], p[:, :, ::-1], p.transpose(0, 2, 1)):
        assert (q == p).all()
    assert designs.fraction(x) == pytest.approx(p.mean((1, 2)))
    y = evolution.offspring(x, rng.random((50, 2)), 500, {b.tobytes() for b in x}, rng)
    assert designs.valid(y).all() and len({b.tobytes() for b in y}) == 500


def test_interface_only_between_unlike_pixels():
    m = simulator.upsample(np.ones((20, 20), int))
    assert (m == simulator.RIGID).all()
    p = np.ones((20, 20), int)
    p[5, 5] = 0
    m = simulator.upsample(p)
    assert m[10, 10] == simulator.SOFT and (m == simulator.INTERFACE).sum() == 8


def test_stiffness_of_uniform_material_and_against_the_dynamic_solver():
    m = simulator.Material()
    for phase in (0, 1):
        assert youngs_modulus(np.full((20, 20), phase), m) == pytest.approx(m.stiffness[phase], rel=1e-6)
    p = designs.expand(designs.random_designs(1, np.random.default_rng(1)))[0]
    slow = dataclasses.replace(m, modulus=m.stiffness, strength=(1e30,) * 3, limit=1e-3)
    _, strain, stress, _, _ = simulator.tensile_test(np.tile(simulator.upsample(p), (2, 1)), slow, every=50)
    late = strain > 5e-4
    assert np.polyfit(strain[late], stress[late], 1)[0] == pytest.approx(youngs_modulus(p, m), rel=0.02)


def test_uniform_specimen_is_linear_and_breaks_across():
    m = simulator.Material()
    tough, strain, stress, dead, _ = simulator.tensile_test(simulator.specimen(simulator.RIGID), m)
    assert tough == pytest.approx(0.0745e6, rel=0.05)               # the paper's Table S2 value for the rigid material
    assert dead.any(0)[40:].all()                                   # the crack ran through the whole ligament


def test_ranking_and_hypervolume():
    rng = np.random.default_rng(2)
    f = rng.random((60, 2))
    rank, _ = evolution.rank_and_crowding(f)
    dominated = np.array([((f >= p).all(1) & (f > p).any(1)).any() for p in f])
    assert ((rank == 0) == ~dominated).all()
    assert evolution.hypervolume([[2.0, 1.0], [1.0, 3.0], [0.5, 0.5]]) == pytest.approx(2 + 2)
    a = evolution.Archive()
    a.add(designs.random_designs(60, rng), f)
    assert a.growth()[-1] == pytest.approx(evolution.hypervolume(f)) and (np.diff(a.growth()) >= 0).all()


def test_search_improves_on_a_toy_problem():
    def score(x):
        phi = designs.fraction(x)
        return np.c_[phi, 1.4 - phi + 0.2 * x[:, 7]]
    a = evolution.drive(evolution.nsga2(designs.random_designs(10, np.random.default_rng(3)), 200, seed=0), score)
    g = a.growth()
    assert len(a.x) == 200 and len(a.seen) == 200 and g[-1] > g[9]


def test_eighth_of_the_specimen_estimates_the_stiffness():
    from matengine.composites.stiffness import fast_modulus
    x = designs.expand(designs.random_designs(30, np.random.default_rng(2)))
    error = np.log(fast_modulus(x) / youngs_modulus(x))
    assert abs(error.mean()) < 0.02 and error.std() < 0.04
    assert fast_modulus(np.ones((1, 20, 20), np.uint8))[0] == pytest.approx(simulator.Material().stiffness[1], rel=1e-9)


def test_growth_equals_the_change_in_hypervolume():
    from matengine.composites.planner import growth
    rng = np.random.default_rng(4)
    for _ in range(100):
        front = rng.random((rng.integers(0, 12), 2)) * [2, 3]
        new = rng.random((5, 2)) * [2.4, 3.5]
        direct = [evolution.hypervolume(np.r_[front, [p]]) - evolution.hypervolume(front) for p in new]
        assert growth(new[:, 0], new[:, 1], front) == pytest.approx(direct, abs=1e-12)


def test_batches_are_chosen_greedily():
    from matengine.composites.planner import _best_batch
    rng = np.random.default_rng(9)
    for size in (0, 5):
        e, t, front = rng.random(15) + 0.2, rng.random((6, 15)) + 0.2, rng.random((size, 2)) + 0.1
        chosen = []
        for _ in range(7):
            area = [np.mean([evolution.hypervolume(np.r_[front, np.c_[e, row][chosen + [i]]]) for row in t]) if i not in chosen else 0 for i in range(15)]
            chosen.append(int(np.argmax(area)))
        assert _best_batch(e, np.log(t), front, 7) == chosen


@pytest.mark.parametrize("kind", ["of_ratio", "of_toughness"])
def test_model_matches_a_textbook_gaussian_process(kind):
    from matengine.composites import planner
    rng = np.random.default_rng(5)
    x = designs.random_designs(60, rng)
    s = np.c_[designs.fraction(x), rng.random((60, 2))]
    y = 0.2 * np.sin(3 * s[:, 1]) + 0.1 * x[:, 5]
    m = getattr(planner.Model, kind)(keep=1).fit(x[:40], s[:40], y[:40])
    best, noise = m.best[0], m.best[0][-1]
    inputs = [(s - s[:40].mean(0)) / s[:40].std(0), x @ planner.BLURRED, x * np.sqrt(designs.SIZE / 400)]
    k = sum(size ** 2 * np.exp(-((z[:, None] - z[None]) ** 2).sum(-1) / 2 / reach ** 2) for z, size, reach in zip(inputs, best[:-1:2], best[1::2]))
    inv = np.linalg.inv(k[:40, :40] + noise ** 2 * np.eye(40))
    offset = inv.sum(0) @ y[:40] / inv.sum()
    cross = k[40:, :40]
    rest = 1 - cross @ inv.sum(0)
    cov = k[40:, 40:] - cross @ inv @ cross.T + np.outer(rest, rest) / inv.sum() + noise ** 2 * np.eye(20)
    mean, sd = m.predict(x[40:], s[40:])
    assert mean == pytest.approx(offset + cross @ inv @ (y[:40] - offset)) and sd == pytest.approx(np.sqrt(np.diag(cov)))
    draws = m.sample(x[40:], s[40:], 40000, rng)
    assert np.abs(draws.mean(0) - mean).max() < 0.03 * sd.max() and np.abs(np.cov(draws.T) - cov).max() < 0.05 * cov.max()


def test_blur_keeps_the_mean_and_respects_symmetry():
    from matengine.composites.planner import BLURRED
    x = designs.random_designs(5, np.random.default_rng(3))
    blurred = x @ BLURRED / np.sqrt(designs.SIZE / 400)
    pattern = designs.expand(x).astype(float)
    kernel = np.exp(-np.minimum(np.arange(20), 20 - np.arange(20)) ** 2 / 2.0)
    kernel = np.outer(kernel, kernel) / kernel.sum() ** 2
    direct = np.array([[(np.roll(kernel, (i, j), (0, 1)) * p).sum() for i in range(20) for j in range(20)] for p in pattern]).reshape(-1, 20, 20)
    assert blurred[:, designs.ORBIT] == pytest.approx(direct, abs=2e-3)


def test_redrawn_rectangles():
    from matengine.composites.planner import redraw
    rng = np.random.default_rng(8)
    parent = designs.random_designs(1, rng)
    x = redraw(parent, 400, rng)
    assert x.shape == (400, designs.K) and set(np.unique(x)) == {0, 1} and x[:, designs.CORNER].all()
    changed = (x != parent).sum(1)
    assert changed.max() > 15 and np.median(changed) > 1            # larger steps than single pixels


def test_planner_unlearns_the_bias_of_a_cheap_test():
    """A cheap test that rewards the wrong pixels must not mislead the search once a few full tests are in."""
    from matengine.composites.planner import FULL, QUICK, Search
    weight = np.random.default_rng(6).normal(size=(2, designs.K)) * [[0.03], [0.05]]
    stiffness = lambda p: 1e9 * (0.1 + 1.6 * (np.asarray(p).mean((1, 2)) - 0.45))
    tough = lambda x, cheap: 1e6 * np.exp(1.2 - 2.2 * (designs.fraction(x) - 0.5) + x @ weight[0] + (x @ weight[1] if cheap else 0))
    search = Search(0, tests=(QUICK, FULL), counts=(100, 10), first=100, warmup=400, stiffness=stiffness)
    for test, x in search:
        assert designs.valid(x).all()
        search.tell(tough(x, test is QUICK))
        if len(search.order) == 60:
            break
    x, f = search.results
    assert len({b.tobytes() for b in x}) == 60                      # no design is fully tested twice
    direct = evolution.drive(evolution.nsga2(designs.random_designs(10, np.random.default_rng(7)), 600, batch=10, seed=0),
                             lambda x: np.c_[stiffness(designs.expand(x)), tough(x, False)])
    assert evolution.hypervolume(f) > direct.growth()[-1]           # better with 60 full tests than the plain search with 600
