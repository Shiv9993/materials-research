"""Other materials: constants drawn at random around the calibrated ones, inside the ranges that Li et al. publish (Tables S9 and S10)."""
import json
from dataclasses import replace

import numpy as np

from .simulator import Material

STIFFNESS = (8e5, 1.2e6), (2.08e9, 3.12e9), (4.48e8, 6.72e8)        # soft, rigid, interface; Young's modulus in the stiffness test, Pa
MODULUS = (5e5, 5e8), (5e7, 1e9), (1e7, 5e8)                        # Young's modulus in the toughness test, Pa
POISSON = (0.4, 0.5), (0.2, 0.4), (0.3, 0.4)
STRENGTH = (5e4, 1e6), (5e5, 1e7), (1e6, 1e8)                       # J/m3
DAMPING = 2e4, 4e6                                                  # 1/s


FACTOR = 3.0


def random_material(seed, factor=FACTOR):
    """Every constant of the toughness test lies within `factor` of the calibrated value, evenly on a logarithmic scale; Young's moduli of
    the stiffness test and Poisson's ratios are spread evenly over the published ranges."""
    rng, base = np.random.default_rng([seed, 2302]), Material()

    def near(value, limits):
        return float(np.exp(rng.uniform(np.log(max(limits[0], value / factor)), np.log(min(limits[1], value * factor)))))

    stiffness = tuple(float(rng.uniform(*r)) for r in STIFFNESS)
    modulus = tuple(near(v, r) for v, r in zip(base.modulus, MODULUS))
    poisson = tuple(float(rng.uniform(*r)) for r in POISSON)
    strength = tuple(near(v, r) for v, r in zip(base.strength, STRENGTH))
    return replace(base, stiffness=stiffness, modulus=modulus, poisson=poisson, strength=strength, damping=near(base.damping, DAMPING))


def read_material(path):
    """The material described by a JSON file, in SI units: any of stiffness, modulus, poisson, strength (each soft, rigid, interface) and damping.
    What is missing keeps its calibrated value. Also returns the names of constants outside the range on which the planner's memory was built."""
    base, ranges = Material(), dict(stiffness=STIFFNESS, modulus=MODULUS, poisson=POISSON, strength=STRENGTH, damping=(DAMPING,))
    with open(path, encoding="utf-8") as f:
        given = json.load(f)
    if not isinstance(given, dict) or set(given) - set(ranges):
        raise ValueError(f"{path} must be a JSON object with some of the keys {', '.join(ranges)}")
    unusual = []
    for name, value in given.items():
        usual, limits = np.atleast_1d(getattr(base, name)), np.array(ranges[name])
        try:
            v = np.atleast_1d(np.array(value, float))
        except (TypeError, ValueError):
            v = np.empty(0)
        if v.shape != usual.shape or not (v > 0).all() or name == "poisson" and v.max() >= 1:
            raise ValueError(f"{path}: {name} needs {len(usual)} positive number{'s' * (len(usual) > 1)}, for example {', '.join(f'{u:g}' for u in usual)}")
        if name in ("modulus", "strength", "damping"):
            limits = np.c_[np.maximum(limits[:, 0], usual / FACTOR), np.minimum(limits[:, 1], usual * FACTOR)]
        if ((v < limits[:, 0]) | (v > limits[:, 1])).any():
            unusual.append(name)
        given[name] = tuple(v.tolist()) if len(usual) > 1 else float(v[0])
    return replace(base, **given), unusual
