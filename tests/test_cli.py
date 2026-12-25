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
    assert len(rows) == 4 and "published recipes for this pair" in note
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
