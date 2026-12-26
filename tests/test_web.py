"""The page in web/ has to give the answers of the Python finder and state the numbers of the benchmark."""
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem + "_for_web", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load(ROOT / "benchmarks" / "reactions.py")
PAGE, APP = (ROOT / "web" / "index.html").read_text("utf8"), (ROOT / "web" / "app.js").read_text("utf8")
result = lambda part: json.loads((ROOT / "results" / "reactions" / f"{part}.json").read_text("utf8"))
listed = lambda name: json.loads(re.sub(r",\s*\]", "]", re.search(rf"const {name} = (\[\[.*?\]\]);", APP, re.S)[1]))


def test_page_data_comes_from_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["web_data.py", str(tmp_path)])
    load(ROOT / "scripts" / "web_data.py").main()
    for name in ("materials.csv", "recipes.json"):
        assert (tmp_path / name).read_bytes() == (ROOT / "web" / name).read_bytes()


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_javascript_answers_like_python():
    Q = bench.questions(bench.finder(), seed=11, share_of=.1)
    J = bench.javascript(Q)["answers"]
    assert len(J) == len(Q) > 60
    wrong = [(q, d) for q, j in zip(Q, J) for d in [bench.differences(q, bench.ask(q), j)] if d]
    assert not wrong


def test_slow_materials_on_the_page():
    f, days = bench.finder(), result("days")
    slow = days["usually a day or more"]
    assert f"{slow['products']} materials in the table usually take a day or more" in PAGE
    assert f"For {slow['surely fast way']} of them" in PAGE and f"burned only {slow['burned in papers']} of these" in PAGE
    for product, hours, burned in listed("DAYS"):
        i = f.table.find(product)
        first = next(r for r in f.make(product, 5)[0] if r.speed != "F" and r.sure and r.lasts >= r.own)
        assert f.furnace[i][2] == hours and bool(f.papers.get(i)) == bool(burned) and not first.violent
        assert 2 <= first.simulate()["seconds"] <= 6


def test_accuracy_on_the_page():
    r, possible = result("published"), result("possible")
    want = [r["sealed 2"]["all"], r["sealed 2"]["sure ones"], r["everything together"]["all"], possible["called possible"], r["by itself, or only after preheating"]]
    assert [tuple(x[1:3]) for x in listed("PROOF")] == [(w["right"], w["of"]) for w in want]
    first = r["sealed 2"]
    assert f"{first['fast']['of']} burning reactions and {first['furnace']['of']} furnace recipes" in APP
    assert f"sure in {100 * first['sure ones']['of'] / first['all']['of']:.0f} %" in APP
