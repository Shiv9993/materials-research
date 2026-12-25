"""Other materials: constants drawn at random around the calibrated ones, inside the ranges that Li et al. publish (Tables S9 and S10)."""
from dataclasses import replace

import numpy as np

from .simulator import Material

STIFFNESS = (8e5, 1.2e6), (2.08e9, 3.12e9), (4.48e8, 6.72e8)        # soft, rigid, interface; Young's modulus in the stiffness test, Pa
MODULUS = (5e5, 5e8), (5e7, 1e9), (1e7, 5e8)                        # Young's modulus in the toughness test, Pa
POISSON = (0.4, 0.5), (0.2, 0.4), (0.3, 0.4)
STRENGTH = (5e4, 1e6), (5e5, 1e7), (1e6, 1e8)                       # J/m3
DAMPING = 2e4, 4e6                                                  # 1/s


def random_material(seed, factor=3.0):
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
