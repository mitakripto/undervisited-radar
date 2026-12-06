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
  and blended through their within-snapshot percentile ranks with
  weights 0.25 (logistic), 0.25 (ridge) and 0.50 (GBM). Their constants
  are stored as plain data in `model.json`; the program itself is fully
  deterministic and runs in a fraction of the 2-second case budget.

## What changed in version 2

Two lessons from the first version's misses, both chosen by
leave-one-snapshot-out cross-validation rather than by fitting the
public examples directly:

- **Slope reliability shrinkage, made explicit.** The log-linear slope,
  its recent-window variant, its t-statistic and the consistency term
  are all scaled by `n_active / (n_active + 3)`, where `n_active` is
  the number of days with any visits. A slope read off three observed
  days is mostly noise — a young launch that dips on days two and three
  is not necessarily fading — yet version 1 took such slopes at face
  value, and the resulting penalty buried exactly the young games that
  ramped up after the snapshot. Shrinking by observed-days reliability
  keeps the trajectory signal where it is earned and mutes it where it
  is guessed.
- **Shorter quiet-week lists: 6 picks down to 3.** A quiet week holds
  only two to four true breakouts, so every extra pick is usually a
  non-breakout that pushes real ones down the list and inflates the
  DCG denominator the score is divided by. Concentrating the quiet
  budget on the three strongest candidates scored better on every
  quiet practice week under cross-validation; normal (7) and viral
  (10) budgets were left unchanged because those weeks hold enough
  breakouts to fill them.

The model constants in `model.json` were refitted with these changes
in place; the input/output contract, the drift gate and the feature
set are unchanged from version 1.

Validation on the 13 public examples and leave-one-snapshot-out
cross-validation numbers are recorded in the repository history of this
entry's build notes.
