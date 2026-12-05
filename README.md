# Undervisited Radar — Breakout Ranker

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
on [make.fun](https://make.fun).

## What it does

`main.py` (Python 3.13, standard library only) reads each snapshot mounted
by the program/v1 harness — one `<id>.in` JSON file in `MAKEFUN_INPUT_DIR`
(`/input`) per case — and writes the mirrored `<id>.out` in
`MAKEFUN_OUTPUT_DIR` (`/output`): a ranked list of at most 10 games with
fewer than 25,000 visits that are predicted to reach 100,000 visits within
30 days, or an empty list when the snapshot looks like a week in which
nothing breaks out.

## Approach

- **Week-kind first.** The median recent/early daily-visits ratio of the
  established games (≥ 25k visits) measures the platform drift of the
  simulated week. Quiet, normal and viral weeks get different pick
  budgets (3 / 7 / 10 — quiet weeks hold only a handful of breakouts, so
  the picks are concentrated on the strongest candidates); below a
  drift of 0.84 the week is treated as a no-breakout week and the
  answer is an empty list — the only answer that scores on such weeks.
- **Durable growth, not spikes.** Each eligible game is described by 20
  features of its 14 daily counts and metadata: log-linear growth slope
  and its t-statistic, the cleanliness of the exponential fit (residual),
  recent levels, favorites ratio and average session length (staying
  power), consistency, spike share, age and the distance still needed.
  Trajectory estimates from only a few active days are shrunk toward
  neutral (a 3-day-old launch's apparent decline is mostly noise), with
  the shrinkage weight growing with the number of observed days.
- **Fitted ensemble.** A logistic model (breakout probability), a ridge
  model (expected 30-day future visits) and a small gradient-boosted
  tree ensemble, all fitted on the bounty's 12 public practice snapshots
  and combined by within-snapshot percentile ranks. Their constants are
  stored as plain data in `model.json`; the program itself is fully
  deterministic and runs in a fraction of the 2-second case budget.

Validation on the 13 public examples and leave-one-snapshot-out
cross-validation numbers are recorded in the repository history of this
entry's build notes.
