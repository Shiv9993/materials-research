"""Recipe model: data, metrics, leakage guards, sampling and descriptors for new templates."""
import numpy as np
import pytest

from matengine.synthesis import TEST, TRAIN, VAL, RecipeModel, Recipes, Structures, metrics
from matengine.synthesis.osda import describe

MODEL = "models/recipes_train.npz"


@pytest.fixture(scope="module")
def recipes():
    return Recipes.load()


@pytest.fixture(scope="module")
def structures():
    return Structures.load()


@pytest.fixture(scope="module")
def model(recipes, structures):
    from pathlib import Path
    return RecipeModel.load(Path(__file__).resolve().parents[1] / MODEL, recipes, structures)


def test_no_test_material_occurs_in_training_or_validation(recipes, structures):
    """DiffSyn holds out whole (zeolite, OSDA) pairs for the test. Its validation set is split off by recipe, so that one
    does share materials with training."""
    pair = recipes.zeolite.astype(np.int64) * 10_000 + recipes.osda
    train, val, test = (set(pair[recipes.split == s]) for s in (TRAIN, VAL, TEST))
    assert not test & (train | val)
    assert sum(not structures.is_dense[k // 10_000] for k in test) == 372     # systems scored by DiffSyn's evaluation code


def test_quantiles_are_monotone_and_bounded(recipes):
    q = recipes.quantile
    assert q.min() >= 0 and q.max() <= 1
    for j in range(12):
        order = np.argsort(recipes.raw[:, j], kind="stable")
        assert (np.diff(q[order, j]) >= -1e-6).all()


def test_model_never_uses_a_recipe_from_the_held_out_split(model, recipes):
    test = recipes.split == TEST
    pairs = recipes.systems(np.flatnonzero(test))[0][:40]
    for p in model.predict_pairs(pairs):
        assert not test[p.rows].any()
        assert p.p.min() >= 0 and p.p.sum() == pytest.approx(1)


def test_samples_are_real_recipes_and_consistent(model, recipes):
    pairs = recipes.systems(np.flatnonzero(recipes.split == TEST))[0][:40]
    for p in model.predict_pairs(pairs):
        s = p.sample(100, seed=1)
        assert len(s) == 100 and np.isin(s, p.rows).all()
        assert (s == p.sample(100, seed=1)).all()
        assert metrics.contradictions(recipes.raw[s], recipes.names, recipes.scale) == 0


def test_contradiction_check_catches_a_mixed_up_recipe(recipes):
    x = recipes.raw[:1].copy()
    si_ge, si_b = recipes.names.index("Si/Ge"), recipes.names.index("Si/B")
    x[0, si_ge], x[0, si_b] = recipes.scale[si_ge] / 2, 0         # silicon is and is not in the gel
    assert metrics.contradictions(x, recipes.names, recipes.scale) == 1


def test_metrics_on_cases_with_a_known_answer(recipes):
    x = recipes.raw[:30]
    assert metrics.wasserstein(x, x, recipes.scale) == pytest.approx(0, abs=1e-9)
    assert metrics.coverage(x, x) == (1, 1)
    assert np.nanmax(metrics.mean_errors(x, x)) == 0
    far = x + 100 * recipes.scale
    assert metrics.coverage(far, x) == (0, 0)
    a, b = np.full((5, 12), .2), np.full((3, 12), .7)
    assert metrics.crps(a, b) == pytest.approx(.5)                 # point forecast: the score is the absolute error


def test_a_known_molecule_is_recognised_in_any_spelling(structures):
    from rdkit import Chem
    i = next(i for i, s in enumerate(structures.osdas) if s.startswith("C[N+](C)(C)C12CC3CC"))
    other = Chem.MolToSmiles(Chem.MolFromSmiles(structures.osdas[i]), canonical=False, doRandom=True)
    assert structures.pair("CHA", other)[1] == i
    with pytest.raises(KeyError):
        structures.pair("ZZZ", structures.osdas[i])
    with pytest.raises(ValueError):
        structures.pair("CHA", "C1CC")


def test_descriptors_of_a_new_template_match_the_stored_ones(structures):
    names = list(structures.osda_desc_names)
    stored = structures.osda_desc * structures.osda_desc_scale + structures.osda_desc_mean
    rng, errors = np.random.default_rng(0), []
    simple = [i for i, s in enumerate(structures.osdas) if not structures.is_free[i] and "." not in s and len(s) < 40]
    for i in rng.choice(simple, 15, replace=False):
        value, fingerprint = describe(structures.osdas[i], names)
        assert (fingerprint == structures.fingerprints[i]).all()
        errors.append((value - stored[i]) / structures.osda_desc_scale)
    assert np.median(np.abs(errors), 0).max() < 0.35               # in standard deviations over all templates


def test_a_template_never_reported_before_gets_a_prediction(recipes):
    fresh = Structures.load()
    n = len(fresh.osdas)
    pair = fresh.pair("MFI", "CCC[N+](CCC)(CCC)CCCF")
    assert pair[1] == n == len(fresh.osdas) - 1
    from pathlib import Path
    m = RecipeModel.load(Path(__file__).resolve().parents[1] / MODEL, recipes, fresh)
    p = m.predict_pairs(np.array([pair]))[0]
    assert np.isfinite(p.p).all() and p.p.sum() == pytest.approx(1)
