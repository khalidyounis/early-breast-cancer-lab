import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from evallab import bench, ledger, power, shortcut


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo")
    script = pathlib.Path(__file__).parents[1] / "examples" / "make_demo.py"
    subprocess.run([sys.executable, str(script)], cwd=folder, check=True)
    return folder / "demo_exams.csv"


def test_split_is_fixed_and_by_person(demo):
    table = bench.load(demo)
    assert table.groupby("person").half.nunique().max() == 1
    assert bench.half_of(123) == bench.half_of(123)
    assert 0.45 < (table.half == "explore").mean() < 0.55


def test_auc_matches_a_direct_count():
    table = pd.DataFrame({"person": range(6), "case": [1, 1, 0, 0, 0, 0]})
    score = np.array([3.0, 1.0, 2.0, 0.0, 1.0, 0.5])
    result = bench.evaluate(table, {"s": score}, draws=50, min_controls=1)
    assert result["s"]["auc"] == pytest.approx((4 + 2.5) / 8)


def test_good_idea_beats_baseline_and_looks_are_counted(demo, tmp_path, capsys):
    log = tmp_path / "log.jsonl"
    args = ["--table", str(demo), "--baseline", "baseline", "--strata", "site", "year", "--draws", "300", "--log", str(log)]
    bench.main(args + ["--name", "good", "--score-col", "good_idea", "--predict", "a clear gain"])
    record = json.loads(log.read_text().splitlines()[0])
    assert record["gains"]["baseline"]["interval"][0] > 0 and record["predict"] == "a clear gain"
    bench.main(["--looks", "--log", str(log)])
    assert "1 explore" in capsys.readouterr().out


def test_prediction_is_required(demo, tmp_path):
    with pytest.raises(SystemExit):
        bench.main(["--table", str(demo), "--baseline", "baseline", "--name", "x", "--score-col", "good_idea", "--log", str(tmp_path / "l.jsonl")])


def test_confirm_half_is_used_once(demo, tmp_path):
    args = ["--table", str(demo), "--baseline", "baseline", "--name", "good", "--score-col", "good_idea", "--predict", "gain", "--confirm", "--draws", "100", "--log", str(tmp_path / "l.jsonl")]
    bench.main(args)
    with pytest.raises(SystemExit, match="already been scored"):
        bench.main(args)


def test_strata_remove_a_site_shortcut(demo):
    table = bench.load(demo)
    pooled = bench.evaluate(table, {"s": table.shortcut_idea.values}, draws=50)["s"]["auc"]
    within = bench.evaluate(table, {"s": table.shortcut_idea.values}, strata=["site"], draws=50)["s"]["auc"]
    assert pooled > 0.56 and abs(within - 0.5) < 0.03


def test_shortcut_detector_flags_the_site_reader(demo):
    table = pd.read_csv(demo)
    assert shortcut.check(table, "case", "shortcut_idea", ["site"])["flags"]
    assert not shortcut.check(table, "case", "good_idea", ["year"])["flags"]


def test_power_numbers():
    r = power.summary(0.15, 283, 0.02, gate=0.02)
    assert r["se"] == pytest.approx(0.15 / 283 ** 0.5)
    assert r["reach_gate"] == pytest.approx(0.5)
    assert 0.55 < r["power"] < 0.65
    assert power.spread_from_interval(-0.004, 0.031, 283) == pytest.approx(0.150, abs=0.002)


def test_ledger_search_and_ids(tmp_path):
    entries = [{"id": "E01", "date": "2026-01-01", "goal": "g", "idea": "texture reader", "data": "d", "verdict": "FAILED", "numbers": "n", "lesson": "density again", "keywords": "texture"}]
    path = tmp_path / "ledger.json"
    ledger.save(path, entries)
    assert ledger.search(ledger.load(path), ["density"])[0]["id"] == "E01"
    assert ledger.search(entries, ["genetics"]) == []
    assert ledger.next_id(entries) == "E02"
