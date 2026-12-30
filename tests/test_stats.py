"""Each statistic, checked against a small case worked out by hand."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abtest import stats  # noqa: E402


def test_two_shares_by_hand():
    # 200 of 1,000 against 250 of 1,000
    t = stats.two_proportion_test(200, 1000, 250, 1000)
    assert t["diff"] == pytest.approx(0.05)
    assert t["relative"] == pytest.approx(0.25)
    # pooled share 0.225 -> standard error sqrt(0.225 * 0.775 * 0.002) = 0.018675 -> z = 2.6774
    assert t["z"] == pytest.approx(2.6774, abs=1e-4)
    assert t["p_value"] == pytest.approx(0.00742, abs=1e-5)
    # range: 0.05 +/- 1.96 * sqrt(0.2 * 0.8 / 1000 + 0.25 * 0.75 / 1000) = 0.05 +/- 0.03654
    assert t["lo"] == pytest.approx(0.01346, abs=1e-5)
    assert t["hi"] == pytest.approx(0.08654, abs=1e-5)


def test_equal_shares_show_no_difference():
    t = stats.two_proportion_test(300, 1000, 300, 1000)
    assert t["diff"] == 0 and t["p_value"] == pytest.approx(1.0)
    assert t["lo"] < 0 < t["hi"]


def test_averages_by_hand():
    # means 10 and 11, variance 4 in both, 400 players each: standard error sqrt(4/400 + 4/400) = 0.14142
    t = stats.mean_difference_test(10, 4, 400, 11, 4, 400)
    assert t["diff"] == pytest.approx(1.0)
    assert t["z"] == pytest.approx(7.0711, abs=1e-4)
    assert t["lo"] == pytest.approx(1 - 1.959964 * 0.141421, abs=1e-4)


def test_split_check():
    assert stats.split_test(5000, 5000)["p_value"] == pytest.approx(1.0)
    # 5,200 against 4,800: chi-square = 200^2 / 5000 * 2 = 16, which is z = 4
    t = stats.split_test(5200, 4800)
    assert t["chi2"] == pytest.approx(16.0)
    assert t["p_value"] == pytest.approx(6.33e-5, rel=1e-2)
    assert t["share_a"] == pytest.approx(0.52)


def test_sample_size_by_hand():
    # 10% to 12%: (1.959964 + 0.841621)^2 * (0.1 * 0.9 + 0.12 * 0.88) / 0.02^2 = 3,838.1
    assert stats.sample_size_per_group(0.10, 0.02) == 3839
    # a drop of the same size needs a little fewer players, because 8% varies less than 12%
    assert stats.sample_size_per_group(0.10, -0.02) < 3839


def test_detectable_change_agrees_with_sample_size():
    change = stats.smallest_detectable_change(0.20, 40_000, 40_000)
    needed = stats.sample_size_per_group(0.20, change)
    assert abs(needed - 40_000) / 40_000 < 0.02
    # four times the players halves the change the test can catch
    assert stats.smallest_detectable_change(0.20, 160_000, 160_000) == pytest.approx(change / 2)


def test_resampling_is_repeatable_and_sensible():
    one = stats.bootstrap_share_difference(1900, 10_000, 1800, 10_000, draws=2000, seed=1)
    two = stats.bootstrap_share_difference(1900, 10_000, 1800, 10_000, draws=2000, seed=1)
    assert one["diffs"] == two["diffs"]
    assert one["lo"] < -0.01 < one["hi"]                       # the difference seen sits inside the range
    assert 0.9 < one["share_below_zero"] < 1.0
    wide_gap = stats.bootstrap_share_difference(3000, 10_000, 1000, 10_000, draws=500, seed=1)
    assert wide_gap["share_below_zero"] == 1.0
    # close to the range from the formula
    formula = stats.two_proportion_test(1900, 10_000, 1800, 10_000)
    assert one["lo"] == pytest.approx(formula["lo"], abs=0.002)
    assert one["hi"] == pytest.approx(formula["hi"], abs=0.002)


def test_method_gives_about_five_false_alarms_in_a_hundred():
    flags = [1] * 4_000 + [0] * 16_000          # one group, 20% retained, nothing to find
    aa = stats.aa_test(flags, runs=400, seed=3)
    assert len(aa["p_values"]) == 400
    assert 0.02 <= aa["false_alarm_rate"] <= 0.09
    assert all(0 <= p <= 1 for p in aa["p_values"])
    assert not math.isnan(aa["false_alarm_rate"])
