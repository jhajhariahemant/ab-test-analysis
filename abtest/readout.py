"""Read the test data, check it, and work out the readout.

The test: a mobile game shows its first gate (a forced wait or a purchase) at
level 30 for one group of new players and at level 40 for the other.
"""
from __future__ import annotations

import csv
import math
from statistics import fmean, median, variance

from . import stats

CONTROL, TREATMENT = "gate_30", "gate_40"
LABELS = {CONTROL: "Gate at level 30", TREATMENT: "Gate at level 40"}
REQUIRED = {"userid", "version", "sum_gamerounds", "retention_1", "retention_7"}

# The rules of the readout, set in one place.
ALPHA = 0.05              # a result counts as real when its p-value is below this
POWER = 0.80              # the chance of catching a change that is really there
SPLIT_ALARM = 0.001       # a split this unlikely means the test itself is broken
OUTLIER_ROUNDS = 10_000   # more rounds than this in 14 days is not a real player (700+ a day)
METRICS_TESTED = 3        # 7-day retention, 1-day retention, rounds played


def _flag(text: str, line: int) -> bool:
    value = text.strip().lower()
    if value not in ("true", "false"):
        raise ValueError(f"line {line}: expected TRUE or FALSE, found {text!r}")
    return value == "true"


def load(path) -> list[dict]:
    """Read the file and refuse anything that is not clean."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        for line, r in enumerate(reader, start=2):
            group = r["version"].strip()
            if group not in (CONTROL, TREATMENT):
                raise ValueError(f"line {line}: unknown group {group!r}")
            try:
                rounds = int(r["sum_gamerounds"])
            except ValueError:
                raise ValueError(f"line {line}: rounds is not a whole number: {r['sum_gamerounds']!r}") from None
            if rounds < 0:
                raise ValueError(f"line {line}: rounds is negative")
            rows.append({"id": r["userid"].strip(), "group": group, "rounds": rounds,
                         "d1": _flag(r["retention_1"], line), "d7": _flag(r["retention_7"], line)})
    if not rows:
        raise ValueError("the file has no rows")
    return rows


def _group(rows: list[dict]) -> dict:
    n = len(rows)
    rounds = [r["rounds"] for r in rows]
    real = [x for x in rounds if x <= OUTLIER_ROUNDS]
    d1, d7 = sum(r["d1"] for r in rows), sum(r["d7"] for r in rows)
    return {"n": n, "d1": d1, "d7": d7, "d1_rate": d1 / n, "d7_rate": d7 / n,
            "rounds_mean_all": fmean(rounds), "rounds_mean": fmean(real), "rounds_var": variance(real),
            "rounds_n": len(real), "rounds_median": median(rounds), "rounds_max": max(rounds),
            "never_played": sum(x == 0 for x in rounds), "outliers": n - len(real)}


def _histogram(values: list[float], lo: float, hi: float, bins: int) -> list[list[float]]:
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        counts[min(bins - 1, max(0, int((v - lo) / width)))] += 1
    return [[lo + i * width, lo + (i + 1) * width, c] for i, c in enumerate(counts)]


def analyse(rows: list[dict], seed: int = 7, draws: int = 10_000, aa_runs: int = 1_000) -> dict:
    """Everything the readout shows, as one plain dict."""
    a_rows = [r for r in rows if r["group"] == CONTROL]
    b_rows = [r for r in rows if r["group"] == TREATMENT]
    if not a_rows or not b_rows:
        raise ValueError("both groups are needed")
    a, b = _group(a_rows), _group(b_rows)

    # ---- is the test itself sound?
    split = stats.split_test(a["n"], b["n"])
    never = stats.two_proportion_test(a["never_played"], a["n"], b["never_played"], b["n"])
    ids = [r["id"] for r in rows]
    outliers = a["outliers"] + b["outliers"]
    checks = [
        {"name": "One row per player",
         "status": "pass" if len(ids) == len(set(ids)) else "fail",
         "detail": f"{len(ids):,} rows, {len(set(ids)):,} players"},
        {"name": "Split between the two groups",
         "status": "fail" if split["p_value"] < SPLIT_ALARM else ("note" if split["p_value"] < 0.01 else "pass"),
         "detail": f"{a['n'] / len(rows):.1%} and {b['n'] / len(rows):.1%} of players; p = {split['p_value']:.3f}, "
                   f"above the alarm level of {SPLIT_ALARM} but worth knowing"
                   if SPLIT_ALARM <= split["p_value"] < 0.01 else
                   f"{a['n'] / len(rows):.1%} and {b['n'] / len(rows):.1%} of players; p = {split['p_value']:.3f}"},
        {"name": "Players who never played a round",
         "status": "pass" if never["p_value"] >= ALPHA else "note",
         "detail": f"{never['p_a']:.1%} and {never['p_b']:.1%}; p = {never['p_value']:.2f}, the same in both groups"
                   if never["p_value"] >= ALPHA else
                   f"{never['p_a']:.1%} and {never['p_b']:.1%}; p = {never['p_value']:.3f}, not the same in both groups"},
        {"name": "Impossible values",
         "status": "note" if outliers else "pass",
         "detail": f"{outliers} player with {max(a['rounds_max'], b['rounds_max']):,} rounds in 14 days; "
                   "left out of the rounds comparison only" if outliers == 1 else
                   (f"{outliers} players above {OUTLIER_ROUNDS:,} rounds; left out of the rounds comparison only"
                    if outliers else f"no player above {OUTLIER_ROUNDS:,} rounds")},
    ]
    trusted = all(c["status"] != "fail" for c in checks)

    # ---- the metrics: treatment minus control
    def share_metric(key: str, label: str, role: str) -> dict:
        t = stats.two_proportion_test(a[key], a["n"], b[key], b["n"])
        return {"key": key, "label": label, "role": role, "control": t["p_a"], "treatment": t["p_b"],
                "diff": t["diff"], "lo": t["lo"], "hi": t["hi"], "relative": t["relative"], "p_value": t["p_value"],
                "clear": t["p_value"] < ALPHA, "clear_after_correction": t["p_value"] < ALPHA / METRICS_TESTED}

    d7 = share_metric("d7", "7-day retention", "primary")
    d1 = share_metric("d1", "1-day retention", "secondary")
    r = stats.mean_difference_test(a["rounds_mean"], a["rounds_var"], a["rounds_n"],
                                   b["rounds_mean"], b["rounds_var"], b["rounds_n"])
    rounds = {"control": a["rounds_mean"], "treatment": b["rounds_mean"], "diff": r["diff"], "lo": r["lo"], "hi": r["hi"],
              "p_value": r["p_value"], "clear": r["p_value"] < ALPHA,
              "control_all": a["rounds_mean_all"], "treatment_all": b["rounds_mean_all"],
              "control_median": a["rounds_median"], "treatment_median": b["rounds_median"],
              "outliers": outliers, "outlier_max": max(a["rounds_max"], b["rounds_max"])}

    # ---- how sure, and was the test big enough?
    boot = stats.bootstrap_share_difference(a["d7"], a["n"], b["d7"], b["n"], draws=draws, seed=seed)
    step = 0.0025                                   # the chart runs from the lowest resample to the highest, and always shows zero
    chart_lo = math.floor(min(boot["diffs"][0], -step) / step) * step
    chart_hi = math.ceil(max(boot["diffs"][-1], step) / step) * step
    aa = stats.aa_test([int(x["d7"]) for x in a_rows], runs=aa_runs, alpha=ALPHA, seed=seed)
    power = {"alpha": ALPHA, "power": POWER,
             "detectable_d7": stats.smallest_detectable_change(a["d7_rate"], a["n"], b["n"], ALPHA, POWER),
             "detectable_d1": stats.smallest_detectable_change(a["d1_rate"], a["n"], b["n"], ALPHA, POWER),
             "needed_for_d1": stats.sample_size_per_group(a["d1_rate"], d1["diff"], ALPHA, POWER) if d1["diff"] else None}

    # ---- the decision rule: move the gate only if 7-day retention does not drop
    if not trusted:
        decision = "fix_test"
    elif d7["hi"] < 0:
        decision = "keep_control"
    elif d7["lo"] > 0:
        decision = "ship_treatment"
    else:
        decision = "no_clear_difference"

    return {
        "labels": {"control": LABELS[CONTROL], "treatment": LABELS[TREATMENT]},
        "players": len(rows),
        "groups": {"control": {k: a[k] for k in ("n", "d1", "d7", "d1_rate", "d7_rate", "never_played")},
                   "treatment": {k: b[k] for k in ("n", "d1", "d7", "d1_rate", "d7_rate", "never_played")}},
        "checks": checks, "trusted": trusted,
        "split": {"share_control": split["share_a"], "p_value": split["p_value"], "alarm": SPLIT_ALARM},
        "metrics": [d7, d1], "rounds": rounds, "metrics_tested": METRICS_TESTED,
        "bootstrap": {"draws": boot["draws"], "lo": boot["lo"], "hi": boot["hi"],
                      "share_worse": boot["share_below_zero"],
                      "bins": _histogram(boot["diffs"], chart_lo, chart_hi, 40)},
        "aa": {"runs": aa["runs"], "alpha": ALPHA, "false_alarm_rate": aa["false_alarm_rate"],
               "bins": [c for _, _, c in _histogram(aa["p_values"], 0.0, 1.0, 20)]},
        "power": power,
        "per_100k": {"diff": d7["diff"] * 100_000, "lo": d7["lo"] * 100_000, "hi": d7["hi"] * 100_000},
        "decision": decision,
    }
