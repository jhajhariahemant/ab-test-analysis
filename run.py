"""Read the A/B test, print the readout and write the one-page report.

    python run.py                      # uses data/raw/cookie_cats.csv, writes docs/index.html
    python run.py --csv other.csv      # same analysis on another file with the same columns
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))          # so "abtest" is found wherever the script is started from

from abtest import readout  # noqa: E402
HEADLINES = {
    "keep_control": "Keep the gate at level 30.",
    "ship_treatment": "Move the gate to level 40.",
    "no_clear_difference": "No clear difference: keep the gate where it is.",
    "fix_test": "Fix the test before reading the result.",
}


def pts(x: float) -> str:
    return f"{x * 100:+.2f} pts"


def print_readout(r: dict) -> None:
    c, t = r["groups"]["control"], r["groups"]["treatment"]
    print(f"\nPlayers: {r['players']:,}  ({r['labels']['control']}: {c['n']:,}, {r['labels']['treatment']}: {t['n']:,})")
    print("\nChecks on the test itself")
    for check in r["checks"]:
        print(f"  [{check['status'].upper():4}] {check['name']}: {check['detail']}")
    print("\nResults (level 40 minus level 30)")
    for m in r["metrics"]:
        print(f"  {m['label']:16} {m['control']:.2%} -> {m['treatment']:.2%}   {pts(m['diff'])}"
              f"   95% range {pts(m['lo'])} to {pts(m['hi'])}   p = {m['p_value']:.4f}"
              f"   {'clear' if m['clear'] else 'not clear'}")
    ro = r["rounds"]
    print(f"  {'Rounds played':16} {ro['control']:.2f} -> {ro['treatment']:.2f}   {ro['diff']:+.2f}"
          f"   95% range {ro['lo']:+.2f} to {ro['hi']:+.2f}   p = {ro['p_value']:.4f}"
          f"   {'clear' if ro['clear'] else 'not clear'}")
    b, aa, pw = r["bootstrap"], r["aa"], r["power"]
    print(f"\nResampling ({b['draws']:,} times): level 40 was worse on 7-day retention in {b['share_worse']:.1%} of them;"
          f" 95% range {pts(b['lo'])} to {pts(b['hi'])}")
    print(f"Method check ({aa['runs']:,} splits of one group): {aa['false_alarm_rate']:.1%} false alarms, about {aa['alpha']:.0%} expected")
    print(f"Test size: could catch a change of {pw['detectable_d7'] * 100:.2f} pts in 7-day retention"
          f" and {pw['detectable_d1'] * 100:.2f} pts in 1-day retention")
    if pw["needed_for_d1"]:
        print(f"           confirming the 1-day change would need about {pw['needed_for_d1']:,} players per group")
    k = r["per_100k"]
    print(f"Per 100,000 installs: {k['diff']:+,.0f} players still playing after a week (95% range {k['lo']:+,.0f} to {k['hi']:+,.0f})")
    print(f"\nDecision: {HEADLINES[r['decision']]}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(ROOT / "data" / "raw" / "cookie_cats.csv"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "index.html"))
    ap.add_argument("--repo-url", default="", help="link to the code, shown in the footer when given")
    args = ap.parse_args()

    result = readout.analyse(readout.load(args.csv))
    print_readout(result)

    result["headline"] = HEADLINES[result["decision"]]
    result["repo"] = args.repo_url
    template = (ROOT / "report" / "template.html").read_text(encoding="utf-8")
    html = template.replace("__DATA__", json.dumps(result, separators=(",", ":")).replace("</", "<\\/"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
