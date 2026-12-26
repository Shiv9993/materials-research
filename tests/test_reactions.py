import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

from matengine.reactions import Finder, Reaction, burn, front_speed, furnace_time, parse
from matengine.reactions.thermo import R, T0

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def finder():
    return Finder()


def test_formulas():
    assert parse("Ba(OH)2·8H2O") == {"Ba": 1, "O": 10, "H": 18}
    assert parse("LiNi0.8Co0.1Mn0.1O2")["Ni"] == .8
    assert parse("K₂CO₃") == {"K": 2, "C": 1, "O": 3}
    for bad in ("", "Ti(", "ti", "Ti)2", "TiB-2", "Ti0"):
        with pytest.raises(ValueError):
            parse(bad)


def test_table_finds_every_material_and_balances(finder):
    t = finder.table
    for i in range(0, len(t), 997):
        assert t.find(t.names[i]) == i
    left, right = [t.find(f) for f in ("La2O3", "Li2CO3", "ZrO2")], [t.find(f) for f in ("Li7La3Zr2O12", "CO2")]
    a, b = t.balance(left, right)
    assert np.allclose(a, (1.5, 3.5, 2)) and np.allclose(b, (1, 3.5))
    assert t.balance([t.find("Ti")], [t.find("TiB2")]) is None
    assert t.balance([t.find(f) for f in ("Ti", "B", "TiB2")], [t.find("TiB")]) is None       # more than one way


def test_most_stable_mixture_agrees_with_a_standard_solver(finder):
    t, rng = finder.table, np.random.default_rng(1)
    for _ in range(40):
        use = rng.choice(len(t.elements), rng.integers(2, 6), replace=False)
        v, hot = np.zeros(len(t.elements)), float(rng.uniform(300, 2500))
        v[use] = rng.uniform(.1, 1, len(use))
        got = t.stable(v, hot, .1)
        rows = t.within(use)
        g = t.gibbs(rows, hot) + t.gas[rows] * R * hot * np.log(.1) + t.error[rows] * ~t.measured[rows]
        best = linprog(g / 1e4, A_eq=t.comp[np.ix_(rows, use)].T, b_eq=v[use], method="highs").fun * 1e4
        mine = sum(n * g[np.searchsorted(rows, i)] for i, n in got.items())
        assert abs(mine - best) < 10 * v.sum()                      # J per mol of atoms
        assert np.allclose(sum(n * t.comp[i] for i, n in got.items()), v, atol=1e-4 * v.sum())


@pytest.mark.parametrize("text, kelvin", [("Ti + C -> TiC", 3290), ("Ti + 2 B -> TiB2", 3190), ("Ni + Al -> NiAl", 1911), ("Mo + 2 Si -> MoSi2", 1925), ("5 Ti + 3 Si -> Ti5Si3", 2400)])
def test_own_temperature_near_published(finder, text, kelvin):
    r = finder.equation(text)
    assert abs(r.own / kelvin - 1) < .15 and r.speed == "S" and r.sure


def test_fast_and_slow(finder):
    routes, _ = finder.make("TiB2")
    first = routes[0]
    assert first.speed == "S" and first.sure and {finder.name(i) for i in first.reaction.left} == {"Ti", "B"}
    assert finder.equation("BaCO3 + TiO2 -> BaTiO3 + CO2").speed == "F"
    assert finder.make("TiC", 3)[0][0].reaction.text(finder.name) in ("C + Ti → TiC", "Ti + C → TiC")
    for name in ("LiFePO4", "BaTiO3", "SrFe12O19"):                 # every way is balanced and makes what was asked
        for r in finder.make(name)[0]:
            x = r.reaction
            assert np.allclose(x.n_left @ finder.table.comp[x.left], x.n_right @ finder.table.comp[x.right], atol=1e-6)
            assert finder.table.find(name) in x.right


def test_one_reaction_is_judged_like_many(finder):
    rows, amount = finder.balanced([(finder.table.find("Ti3SiC2"), a, b) for a, b in finder.sets(finder.table.find("Ti3SiC2"))])
    own, speed, sure = finder.judge(rows, amount)
    for k in range(0, len(rows), 7):
        r = finder.route(finder.reaction(rows[k], amount[k]))
        assert "SPF".index(r.speed) == speed[k] and r.sure == sure[k] and abs(r.own - own[k]) < 1e-6


def test_start_from_materials(finder):
    names = [finder.name(r.reaction.right[0]) for r in finder.start(["Ti", "Si", "C"])]
    assert names[0] == "Ti3SiC2" and {"TiC", "Ti5Si3"} <= set(names)
    assert [finder.name(i) for i in finder.start(["BaCO3", "TiO2"])[0].reaction.right] == ["BaTiO3", "CO2"]


def test_dangerous_materials_are_left_out(finder):
    for name in ("KClO3", "NaN3", "NH4NO3", "KMnO4", "BaO2", "KCN"):
        with pytest.raises(ValueError, match="left out|not among"):
            finder.start([name, "Al"])
    assert finder.equation("Fe2O3 + 2 Al -> 2 Fe + Al2O3").violent
    assert not any(r.violent for r in finder.make("Fe3Al", 20)[0])
    for powders in (["Al", "Fe2O3"], ["Al", "CuO"]):                # a violent mixture comes first, as a warning, and without weights
        first = finder.start(powders)[0]
        d = finder.describe(first, simulate=False)
        assert first.violent and "VIOLENT" in " ".join(d["care"]) and "mix (% by weight)" not in d
    for gas in ("F2", "Cl2", "Br2"):
        with pytest.raises(ValueError, match="poison"):
            finder.start(["Mg", gas])
    for r in finder.make("BaTiO3", 20)[0]:
        assert not {finder.name(i) for i in r.reaction.left} & {"BaO2", "Ba(NO3)2", "Ba"}


def test_powders_that_go_off_by_themselves(finder):
    t = finder.table
    flash = lambda pair: finder.flash(*[t.find(x) for x in pair.split()])
    assert all(flash(p) for p in ("Mg S", "Zn S", "Al Fe2O3", "Al CuO", "Ca SiO2", "Li PbO2", "Na FeCl3", "K TiO2", "S PbO2", "P MnO2", "Sr CuS", "Ca Te", "Al I",
                                      "Mg2Si CuO", "P2O5 CaO", "P2O5 NaOH"))
    assert not any(flash(p) for p in ("Al TiO2", "Mg SiO2", "Ti B2O3", "Mg B2O3", "Ti C", "Fe WO3", "C MnO2", "Mg MgO", "P2O5 CaCO3", "Bi Te", "Mg3N2 FeCl3"))
    r = finder.equation("Zn + S + Cu2SnS3 -> Cu2ZnSnS4")            # the whole mixture stays far cooler than its two hottest powders
    assert r.own < 2000 and r.violent and "Zn and S alone can go off" in finder.describe(r, simulate=False)["care"][0]
    for name in ("Li2TiO3", "NaCrO2", "KNbO3", "Cu2ZnSnS4", "MgSiN2", "CaS"):
        for r in finder.make(name, 20)[0]:
            powders = [i for i in r.reaction.left if not t.gas[i]]
            assert not r.violent and not any(finder.flash(a, b) for a in powders for b in powders)


def test_energies_are_sound(finder):
    """Materials that a wrong formula or a coarse calculation once made fall apart on paper."""
    t = finder.table
    for name in ("Nb2O5", "NbO2", "FeWO4", "CuWO4", "Fe2SiO4", "IrS2", "Bi2Te3", "ReSi2", "FeGe", "BaTiO3", "LiCoO2"):
        i = t.find(name)
        assert list(t.stable(t.comp[i])) == [i], name
    assert not {"FeWO", "CuWO", "RhO", "IrS"} & set(t.names)


def test_furnace_records_count_only_the_main_heating_step(finder):
    hours = {name: finder.furnace[finder.table.find(name)][2] for name in ("Nb2AlC", "Ti3SiC2", "BaTiO3", "LiMn2O4")}
    assert hours == {"Nb2AlC": 1, "Ti3SiC2": 3, "BaTiO3": 4, "LiMn2O4": 20}       # not the day of ball milling before it


def test_new_compositions(finder):
    r = finder.make("LiNi0.8Co0.1Mn0.1O2", 3)[0]
    assert r and finder.describe(r[0])["new composition, treated as a mixture of"]
    for bad in ("Xx2O3", "He2Ti", "Ti)2"):
        with pytest.raises(ValueError):
            finder.make(bad)


def test_new_compositions_do_not_change_later_answers(finder):
    fresh, used = Finder(), Finder()
    for name in ("FeAl3", "Ti0.5Zr0.5C"):
        assert used.find(name) >= used.table.known == len(fresh.table)
    for ask in (lambda f: f.start(["Al", "Fe2O3"]), lambda f: f.start(["Ti", "Zr", "C"]), lambda f: f.make("ZrC")[0]):
        a, b = [[(r.reaction.text(f.name), r.speed, r.sure, round(r.gap, 9)) for r in ask(f)] for f in (fresh, used)]
        assert a == b and a


def test_simulated_pellet():
    v = front_speed(2000)[0] / 1e3
    b = burn(2000, 2000, 1100)
    assert b["burned"] and abs(b["speed"] / v - 1) < .15 and abs(b["temperature"].max() / 2000 - 1) < .05
    assert burn(2150, 2000, 1100, start=500)["speed"] > 1.2 * b["speed"]                            # preheating speeds it up
    assert not burn(1200, 2000, 1100)["burned"]                                                     # too much ready-made product puts it out
    assert abs(furnace_time(1100, 12, celsius_new=furnace_time(1100, 12, seconds=10)) - 10) < 1e-6


def test_dilution_cools(finder):
    r = finder.equation("Ti + 2 B -> TiB2")
    t = [r.reaction.own_temperature(T0, diluent=d) for d in (0, .3, .6, .9)]
    assert np.all(np.diff(t) < 0) and t[-1] < 900
    assert isinstance(r.reaction, Reaction)


def test_command_line():
    run = lambda *a: subprocess.run([sys.executable, "-m", "matengine", "react", *a], cwd=ROOT, capture_output=True, text=True)
    p = run("TiB2", "-n", "2")
    assert p.returncode == 0 and "SECONDS, BY ITSELF (sure)" in p.stdout and "Ti" in p.stdout
    d = json.loads(run("from", "Ti", "B", "--json").stdout)
    assert d[0]["product"] == "TiB2" and d[0]["sure"]
    assert json.loads(run("--json", "BaCO3 + TiO2 -> BaTiO3 + CO2").stdout)[0]["speed"].startswith("minutes")
    p = run("NaN3")
    assert p.returncode and "left out" in p.stderr
