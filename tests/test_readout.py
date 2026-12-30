"""The loader and the decision rule, on small hand-made files."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abtest import readout  # noqa: E402

HEADER = "userid,version,sum_gamerounds,retention_1,retention_7\n"


def write(tmp_path, body: str):
    path = tmp_path / "test.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def players(group: str, n: int, kept: int, start: int, rounds: int = 20) -> list[dict]:
    """n players in a group, of whom `kept` are still playing after 7 days."""
    return [{"id": str(start + i), "group": group, "rounds": rounds, "d1": i < kept * 2, "d7": i < kept} for i in range(n)]


def test_load_reads_a_clean_file(tmp_path):
    rows = readout.load(write(tmp_path, "1,gate_30,3,FALSE,FALSE\n2,gate_40,165,true,False\n"))
    assert rows == [{"id": "1", "group": "gate_30", "rounds": 3, "d1": False, "d7": False},
                    {"id": "2", "group": "gate_40", "rounds": 165, "d1": True, "d7": False}]


@pytest.mark.parametrize("body, problem", [
    ("1,gate_50,3,FALSE,FALSE\n", "unknown group"),
    ("1,gate_30,3,yes,FALSE\n", "expected TRUE or FALSE"),
    ("1,gate_30,-4,FALSE,FALSE\n", "negative"),
    ("1,gate_30,many,FALSE,FALSE\n", "not a whole number"),
    ("", "no rows"),
])
def test_load_refuses_bad_rows(tmp_path, body, problem):
    with pytest.raises(ValueError, match=problem):
        readout.load(write(tmp_path, body))


def test_load_refuses_a_file_without_the_columns(tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("userid,version\n1,gate_30\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        readout.load(path)


def test_decision_keep_when_the_change_is_worse():
    rows = players("gate_30", 5000, 1000, 0) + players("gate_40", 5000, 800, 10_000)
    r = readout.analyse(rows, draws=500, aa_runs=50)
    assert r["decision"] == "keep_control"
    assert r["metrics"][0]["key"] == "d7" and r["metrics"][0]["diff"] == pytest.approx(-0.04)
    assert r["per_100k"]["diff"] == pytest.approx(-4000)
    assert r["bootstrap"]["share_worse"] == 1.0
    assert sum(c for _, _, c in r["bootstrap"]["bins"]) == 500        # every resample is in the chart
    assert sum(r["aa"]["bins"]) == 50


def test_decision_ship_when_the_change_is_better():
    rows = players("gate_30", 5000, 800, 0) + players("gate_40", 5000, 1000, 10_000)
    assert readout.analyse(rows, draws=500, aa_runs=50)["decision"] == "ship_treatment"


def test_decision_no_clear_difference():
    rows = players("gate_30", 5000, 1000, 0) + players("gate_40", 5000, 990, 10_000)
    r = readout.analyse(rows, draws=500, aa_runs=50)
    assert r["decision"] == "no_clear_difference"
    assert r["metrics"][0]["lo"] < 0 < r["metrics"][0]["hi"]


def test_a_broken_split_stops_the_readout():
    rows = players("gate_30", 6000, 1200, 0) + players("gate_40", 4000, 600, 10_000)
    r = readout.analyse(rows, draws=500, aa_runs=50)
    assert r["decision"] == "fix_test" and not r["trusted"]
    assert [c["status"] for c in r["checks"] if c["name"].startswith("Split")] == ["fail"]


def test_duplicate_players_stop_the_readout():
    rows = players("gate_30", 5000, 1000, 0) + players("gate_40", 5000, 800, 0)      # same ids in both groups
    assert readout.analyse(rows, draws=500, aa_runs=50)["decision"] == "fix_test"


def test_an_impossible_player_is_left_out_of_rounds_only():
    rows = players("gate_30", 5000, 1000, 0) + players("gate_40", 5000, 1000, 10_000)
    rows[0]["rounds"] = 49_854
    r = readout.analyse(rows, draws=500, aa_runs=50)
    assert r["rounds"]["outliers"] == 1 and r["rounds"]["outlier_max"] == 49_854
    assert r["rounds"]["control"] == pytest.approx(20) and r["rounds"]["control_all"] > 29
    assert r["groups"]["control"]["n"] == 5000                      # still counted for retention
    assert [c["status"] for c in r["checks"] if c["name"] == "Impossible values"] == ["note"]
