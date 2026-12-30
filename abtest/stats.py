"""The statistics behind an A/B test readout, in plain Python.

Every function takes plain numbers and returns a small dict, so each one can be
checked by hand. Only the standard library is used.
"""
from __future__ import annotations

import math
import random
from statistics import NormalDist

NORMAL = NormalDist()


def two_proportion_test(x_a: int, n_a: int, x_b: int, n_b: int, confidence: float = 0.95) -> dict:
    """Compare two shares, B minus A (for example retention in two groups).

    p-value: two-sided z-test with the pooled share, the usual test of "no difference".
    Range (confidence interval): built from each group's own share.
    """
    p_a, p_b = x_a / n_a, x_b / n_b
    diff = p_b - p_a
    pooled = (x_a + x_b) / (n_a + n_b)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = diff / se_pooled if se_pooled else 0.0
    p_value = 2 * (1 - NORMAL.cdf(abs(z)))
    se = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    k = NORMAL.inv_cdf(1 - (1 - confidence) / 2)
    return {"p_a": p_a, "p_b": p_b, "diff": diff, "relative": diff / p_a if p_a else 0.0,
            "z": z, "p_value": p_value, "lo": diff - k * se, "hi": diff + k * se}


def mean_difference_test(mean_a: float, var_a: float, n_a: int,
                         mean_b: float, var_b: float, n_b: int, confidence: float = 0.95) -> dict:
    """Compare two averages, B minus A (Welch's test; the groups are large, so the normal curve is used)."""
    diff = mean_b - mean_a
    se = math.sqrt(var_a / n_a + var_b / n_b)
    z = diff / se if se else 0.0
    k = NORMAL.inv_cdf(1 - (1 - confidence) / 2)
    return {"diff": diff, "z": z, "p_value": 2 * (1 - NORMAL.cdf(abs(z))), "lo": diff - k * se, "hi": diff + k * se}


def split_test(n_a: int, n_b: int, expected_share_a: float = 0.5) -> dict:
    """Is the split between the groups what was planned? (sample ratio mismatch, a chi-square test)"""
    total = n_a + n_b
    e_a, e_b = total * expected_share_a, total * (1 - expected_share_a)
    chi2 = (n_a - e_a) ** 2 / e_a + (n_b - e_b) ** 2 / e_b
    # with two groups, chi-square has one degree of freedom, which is a squared normal value
    return {"share_a": n_a / total, "chi2": chi2, "p_value": 2 * (1 - NORMAL.cdf(math.sqrt(chi2)))}


def sample_size_per_group(baseline: float, change: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Players needed in each group to detect `change` in a share that starts at `baseline`."""
    p2 = baseline + change
    k = NORMAL.inv_cdf(1 - alpha / 2) + NORMAL.inv_cdf(power)
    return math.ceil(k * k * (baseline * (1 - baseline) + p2 * (1 - p2)) / (change * change))


def smallest_detectable_change(baseline: float, n_a: int, n_b: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """The smallest change in a share this test would catch `power` of the time."""
    k = NORMAL.inv_cdf(1 - alpha / 2) + NORMAL.inv_cdf(power)
    return k * math.sqrt(baseline * (1 - baseline) * (1 / n_a + 1 / n_b))


def bootstrap_share_difference(x_a: int, n_a: int, x_b: int, n_b: int,
                               draws: int = 10_000, confidence: float = 0.95, seed: int = 7) -> dict:
    """Redo the test many times by resampling the players, and see how the difference moves.

    Drawing n players with replacement from a yes/no column gives a Binomial(n, share)
    count of "yes", so each resample is one binomial draw per group.
    """
    rng = random.Random(seed)
    p_a, p_b = x_a / n_a, x_b / n_b
    diffs = sorted(rng.binomialvariate(n_b, p_b) / n_b - rng.binomialvariate(n_a, p_a) / n_a for _ in range(draws))
    tail = (1 - confidence) / 2
    return {"draws": draws, "diffs": diffs,
            "lo": diffs[int(tail * draws)], "hi": diffs[min(draws - 1, int((1 - tail) * draws))],
            "share_below_zero": sum(d < 0 for d in diffs) / draws}


def aa_test(flags: list[int], runs: int = 1_000, alpha: float = 0.05, seed: int = 7) -> dict:
    """Split ONE group at random into two halves, many times, and test each split.

    Nothing differs between the halves, so every "significant" result is a false alarm.
    A sound method gives about `alpha` false alarms (5 in 100).
    """
    rng = random.Random(seed)
    n, total = len(flags), sum(flags)
    half = n // 2
    p_values = []
    for _ in range(runs):
        x_1 = sum(rng.sample(flags, half))
        p_values.append(two_proportion_test(x_1, half, total - x_1, n - half)["p_value"])
    return {"runs": runs, "alpha": alpha, "p_values": p_values,
            "false_alarm_rate": sum(p < alpha for p in p_values) / runs}
