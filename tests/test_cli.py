"""The command line, called the way a user would."""
import csv
import io

import numpy as np
import pytest

from matengine.__main__ import main


def call(capsys, monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["matengine", *map(str, args)])
    main()
    out = capsys.readouterr()
    return list(csv.DictReader(io.StringIO(out.out))), out.err


def write(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    return path


def test_recipe(capsys, monkeypatch):
    rows, note = call(capsys, monkeypatch, "recipe", "CHA", "C[N+](C)(C)C12CC3CC(CC(C3)C1)C2", "-n", 4)
    assert len(rows) == 4 and "published recipes for this pair" in note and "surely with Si" in note
    p = [float(r["probability"]) for r in rows]
    assert p == sorted(p, reverse=True) and all(r["source"].startswith("https://doi.org/10.") for r in rows)


def test_next_experiment(capsys, monkeypatch, tmp_path):
    x = np.linspace(0, 1, 21)
    done = {0, 7, 20}
    f = write(tmp_path / "a.csv", [["x", "yield"], *([v, 1 - (v - 0.6) ** 2 if i in done else ""] for i, v in enumerate(x))])
    rows, note = call(capsys, monkeypatch, "next", f, "--maximise", "-n", 3)
    assert "3 measured, 18 candidates" in note
    chosen = [int(r["row"]) - 1 for r in rows]
    assert len(set(chosen)) == 3 and not done & set(chosen)
    assert 0.35 < x[chosen[0]] < 0.9                                # near the optimum at 0.6


def test_route(capsys, monkeypatch, tmp_path):
    f = write(tmp_path / "b.csv", [["x", "y"], [0, 0], [3, 0], [1, 0], [2, 0]])
    rows, note = call(capsys, monkeypatch, "route", f, "--prove")
    assert [r["row"] for r in rows] == ["1", "3", "4", "2"] and "path length 3" in note and "proven shortest" in note


def test_composite(capsys, monkeypatch, tmp_path):
    from matengine.composites.designs import expand, random_designs
    x = random_designs(4, np.random.default_rng(0))
    library, saved = tmp_path / "library.npz", tmp_path / "pattern.csv"
    np.savez(library, x=np.packbits(x, axis=1), stiffness=np.array([0.5, 0.9, 1.0, 1.4]) * 1e9, toughness=np.array([4.0, 2.0, 3.0, 1.0]) * 1e6)
    monkeypatch.setattr("sys.argv", ["matengine", "composite", "--stiffness", "0.8", "--library", str(library), "--save", str(saved)])
    main()
    assert "stiffness 1.000 GPa, toughness 3.000 MJ/m3" in capsys.readouterr().out      # the toughest that is stiff enough
    assert (np.loadtxt(saved, int, delimiter=",") == expand(x[2:3])[0]).all()
    monkeypatch.setattr("sys.argv", ["matengine", "composite", "--stiffness", "1.2", "--toughness", "2", "--library", str(library)])
    with pytest.raises(SystemExit, match="no verified design"):
        main()


def test_design_for_own_materials(capsys, monkeypatch, tmp_path):
    from matengine.composites import planner
    monkeypatch.setattr(planner, "simulate", lambda job: (1e6 * (1 + job[1].mean()), planner.UNIT))     # stands in for the fracture simulation
    material, folder = tmp_path / "mine.json", tmp_path / "designs"
    material.write_text('{"modulus": [2e6, 8e8, 3e8], "strength": [1e5, 5e6, 9e8]}')
    monkeypatch.setattr("sys.argv", ["matengine", "design", str(material), "--work", "1", "--processes", "1", "--save", str(folder)])
    main()
    out, err = capsys.readouterr()
    assert "strength outside the range" in err and "modulus" not in err and out.count("toughness") == len(list(folder.iterdir())) == 1
    assert np.loadtxt(folder / "design_1.csv", int, delimiter=",").shape == (20, 20)
    for text, message in (('{"strength": [1e5, 5e6]}', "strength needs 3 positive numbers"), ('{"color": 1}', "some of the keys stiffness, modulus")):
        material.write_text(text)
        with pytest.raises(SystemExit, match=message):
            main()


@pytest.mark.parametrize("args, message", [
    (["recipe", "XXX", "C"], "unknown zeolite"),
    (["recipe", "CHA", "C1CC"], "not a valid SMILES"),
    (["next", "missing.csv"], "No such file"),
])
def test_clear_errors(capsys, monkeypatch, args, message):
    monkeypatch.setattr("sys.argv", ["matengine", *args])
    with pytest.raises(SystemExit) as e:
        main()
    assert message in str(e.value)
