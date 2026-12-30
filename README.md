# A/B test analysis: where should a mobile game put its first gate?

A complete readout of one real A/B test, from checks on the data to a decision, in plain
Python. There is nothing to install.

**Live report:** https://jhajhariahemant.github.io/ab-test-analysis/

## The question

Cookie Cats is a mobile puzzle game. At some point a player meets a **gate**: they must wait
or pay before they can play on. The game tested where the first gate should be. New players
were split at random into two groups:

- **Level 30:** the first gate comes at level 30 (how the game already worked).
- **Level 40:** the first gate comes ten levels later.

Which one keeps more players?

## The data

One row per player, 90,189 players: the group, the game rounds played in the first 14 days,
and whether the player came back 1 day and 7 days after installing.

It is the public ["Mobile Games: A/B Testing" dataset](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing)
on Kaggle. The raw file is not stored in this repository. Download `cookie_cats.csv` from
the dataset page and put it in `data/raw/`. The report in `docs/` holds summary numbers only.

## The decision rule

Written down before reading any result:

- **Main measure:** 7-day retention. Move the gate to level 40 only if 7-day retention does not drop.
- **Second measures:** 1-day retention and rounds played per player.
- A change counts as clear at the 5% level, and every range shown is a 95% range.

## The result

| Measure | Level 30 | Level 40 | Change | 95% range | p-value |
|---|---|---|---|---|---|
| **7-day retention** | 19.02% | 18.20% | **-0.82 pts** | -1.33 to -0.31 | 0.002 |
| 1-day retention | 44.82% | 44.23% | -0.59 pts | -1.24 to +0.06 | 0.07 |
| Rounds played per player | 51.34 | 51.30 | -0.04 | -1.38 to +1.30 | 0.95 |

**Decision: keep the gate at level 30.** With the gate at level 40, fewer players are still
playing after a week. The whole range of the 7-day change is below zero, so the drop is very
unlikely to be chance. It is about 820 fewer players still playing after a week for every
100,000 installs (somewhere between 312 and 1,328).

The 1-day change points the same way, but its range crosses zero, so it is not proven.
Rounds played did not change.

## Why the result can be trusted

1. **The test itself was checked first.** One row per player, no missing values, and the
   same share of players who never played in both groups. Two things are noted on the
   report: the split is 49.6% / 50.4% (p = 0.009, above the usual alarm level of 0.001 but
   worth knowing), and one player has 49,854 rounds in 14 days, which is not a real player
   and is left out of the rounds comparison.
2. **Two methods agree.** The range from the formula and the range from replaying the test
   10,000 times by resampling its players are the same: -1.33 to -0.31. Level 40 was worse
   in 99.9% of the replays.
3. **The method does not raise false alarms.** The level-30 group alone was split in two at
   random 1,000 times and tested each time. Nothing differs between the halves, so about
   5% should be flagged. 5.6% were.
4. **The test was big enough for the main measure.** With about 45,000 players per group it
   can catch a change of 0.73 points in 7-day retention, and the change seen is 0.82. For
   1-day retention it can catch 0.93 points and the change seen is 0.59, so that result stays
   open. Proving it would need about 111,000 players per group.
5. **Testing three measures was allowed for.** The 7-day result still holds when the 5% level
   is divided by the three measures tested (p = 0.0016 against 0.0167).

## What this analysis does not claim

- **Nothing about money.** The data has retention and rounds, not purchases. A later gate
  could change what players spend, and this data cannot show it.
- **Nothing about kinds of players.** The data has no player details. Rounds played cannot be
  used to split players either, because the gate itself can change how many rounds a player plays.
- **One test in one game.** The result is about this gate in this game over these 14 days.

## How to run

```
python run.py              # prints the readout and writes the report to docs/index.html
python -m pytest tests     # the statistics and the decision rule, on small hand-made cases
```

The resampling and the method check use a fixed seed, so every run gives the same numbers.

## The files

| File | What it does |
|---|---|
| `abtest/stats.py` | The statistics: test of two shares, test of two averages, split check, test size, resampling, method check. Each takes plain numbers, so each can be checked by hand. |
| `abtest/readout.py` | Reads the file, refuses bad rows, runs the checks and applies the decision rule. The rules are set in one place at the top. |
| `run.py` | Prints the readout and builds the report. |
| `report/template.html` | The report page. `run.py` fills in the numbers. |
| `docs/index.html` | The built report: one page that loads nothing from the internet. |
| `tests/` | 21 tests. |
