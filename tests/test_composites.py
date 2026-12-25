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
