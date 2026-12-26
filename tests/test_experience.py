"""The planner's memory of searches on other materials, on a toy problem without fracture simulations."""
import numpy as np
import pytest

from matengine.composites import designs, evolution
from matengine.composites.experience import FILE, Experience, Recall
from matengine.composites.materials import random_material
from matengine.composites.planner import FULL, MIDDLE, QUICK, Search, simulate

LEVELS = (QUICK, MIDDLE, FULL)


class World:
    """Toughness is a common trend, plus three pattern effects whose sizes depend on the material, plus a bias of the cheaper tests."""

    def __init__(self, seed=0, materials=9):
        rng = np.random.default_rng(seed)
        self.common, self.own = 0.06 * rng.normal(size=designs.K), 0.04 * rng.normal(size=(materials, 3)) @ rng.normal(size=(3, designs.K))
        self.level, self.bias = 0.3 * rng.normal(size=materials), rng.normal(size=(2, designs.K)) * [[0.03], [0.01]]

    def stiffness(self, patterns):
        return 1e9 * (0.1 + 1.6 * (np.asarray(patterns).mean((1, 2)) - 0.45))

    def log_toughness(self, x, material, level):
        cheap = {0: self.bias.sum(0), 1: self.bias[1], 2: 0}[level] + (0.2 * (2 - level)) / designs.K
        return np.log(1e6) + 1.2 - 2.2 * (designs.fraction(x) - 0.5) + self.level[material] + x @ (self.common + self.own[material] + cheap)

    def experience(self, budget=1000, each=40, some=120):
        """What searches on all but the last material leave behind."""
        rng, materials, best = np.random.default_rng(1), range(len(self.level) - 1), []
        for k in materials:
            done = evolution.drive(evolution.nsga2(designs.random_designs(50, rng), budget, batch=50, seed=k),
                                   lambda x: np.c_[self.stiffness(designs.expand(x)), np.exp(self.log_toughness(x, k, 2))])
            best.append(done.x[evolution.best_first(done.f)[:each]])
        x = np.unique(np.concatenate(best), axis=0)
        rows = np.sort(rng.permutation(len(x))[:some])
        quick, middle = (np.stack([self.log_toughness(y, k, level) for k in materials], 1) for level, y in ((0, x), (1, x[rows])))
        full = [(x[r], self.stiffness(designs.expand(x[r])), self.log_toughness(x[r], k, 1), self.log_toughness(x[r], k, 2), np.full(20, k))
                for k in materials for r in [rng.permutation(len(x))[:20]]]
        return Experience(x, quick, rows, middle, tuple(np.concatenate(p) for p in zip(*full)), noise=(0.02, 0.02))


@pytest.fixture(scope="module")
def world():
    return World()


@pytest.fixture(scope="module")
def past(world):
    return world.experience()


def drive(search, world, material, full_tests):
    """Work and hypervolume after every full test."""
    price, spent, curve = {QUICK: 1 / 130, MIDDLE: 1 / 27, FULL: 1.0}, 0.0, []
    for test, x in search:
        assert designs.valid(x).all()
        search.tell(np.exp(world.log_toughness(x, material, LEVELS.index(test))))
        spent += price[test] * len(x)
        if test == FULL:
            curve.append((spent, evolution.hypervolume(search.results[1])))
        if len(search.order) >= full_tests:
            return np.array(curve)


def test_a_few_tests_fix_the_mixture(world, past):
    new = len(world.level) - 1
    truth, middle = world.log_toughness(past.designs, new, 0), world.log_toughness(past.designs[past.rows], new, 1)
    rng, none = np.random.default_rng(2), (np.empty(0, int), np.empty(0))
    before, sd, _ = past.expect(*past.learn(none, none))
    rows, some = rng.permutation(len(truth))[:40], rng.permutation(len(middle))[:10]
    after = past.expect(*past.learn((rows, truth[rows]), (some, middle[some])))[0]
    assert np.std(after - truth) < 0.5 * np.std(before - truth)
    assert np.mean(np.abs(before - truth) < 3 * sd) > 0.95          # it knows how little it knows
    # the same as a textbook Gaussian process whose covariance comes from the other materials
    both = np.r_[rows, len(truth) + some]
    a = np.concatenate([past._features(np.arange(len(truth))), past._features(np.arange(len(middle)), True)])
    base = np.r_[past.quick, past.quick[past.rows] + past.ratio] + a @ np.r_[past.level[0], past.offset[0], np.zeros(a.shape[1] - 2)]
    k = a @ np.diag(np.r_[past.level[1] ** 2, past.offset[1] ** 2, np.ones(a.shape[1] - 2)]) @ a[both].T
    noise = np.diag(np.r_[np.full(40, past.noise[0]), np.full(10, past.noise[1])] ** 2)
    expected = base + k @ np.linalg.solve(k[both] + noise, np.r_[truth, middle][both] - base[both])
    assert after == pytest.approx(expected[:len(truth)], abs=1e-6)


def test_memory_saves_work_on_a_new_material(world, past):
    new = len(world.level) - 1
    small = dict(stiffness=world.stiffness, counts=(100, 10, 1), variants=200, depth=2)
    plain = drive(Search(0, first=50, warmup=200, **small), world, new, 3)
    recall = drive(Recall(0, past, **small), world, new, 3)
    assert recall[recall[:, 0] <= plain[-1, 0]][-1, 1] > 1.15 * plain[-1, 1], (plain, recall)


@pytest.mark.skipif(not FILE.exists(), reason="no memory file")
def test_memory_file():
    past = Experience.load()
    n, m = past.basis.shape
    assert designs.valid(past.designs).all() and len(np.unique(past.designs, axis=0)) == n and past.rows.max() < n
    with np.load(FILE) as f:
        materials, first = f["materials"], (f["source"] == 0).sum()
    assert len(materials) == m and materials.max() < 101 and not {0, 21, 22, 23, 24, 41, 42, 43, 44} & set(materials.tolist())  # kept apart for tests
    assert Experience.load(without=[materials[0]]).basis.shape == (n - first, m - 1)


@pytest.mark.skipif(not FILE.exists(), reason="no memory file")
def test_memory_holds_what_the_simulator_says():
    rng = np.random.default_rng(0)
    with np.load(FILE) as f:
        x, quick, materials = np.unpackbits(f["designs"], axis=1)[:, :designs.K], f["quick"], f["materials"]
    some = [(rng.integers(len(x)), rng.integers(len(materials))) for _ in range(20)]
    again = [np.log(simulate((QUICK, x[i], random_material(int(materials[k]))))[0]) for i, k in some]
    assert np.median(np.abs(np.array(again) - [quick[i, k] for i, k in some])) < 0.005
