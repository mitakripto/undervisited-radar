"""Undervisited Radar: rank the small games most likely to break out.

For every snapshot file in the input directory this program writes the
ranked shortlist of eligible games (visits under 25,000) it expects to
reach 100,000 visits within 30 days.

How it decides:

  * The established games (25k+ visits) reveal the kind of week it is.
    The median of their late-window / early-window daily ratio is the
    platform drift.  A week whose drift falls under the gate is a week
    where nothing breaks out, and the only right answer is an empty
    list.  Otherwise the drift names the regime -- quiet, normal or
    viral -- and the regime sets how many picks are made (a quiet week
    holds only a few breakouts, so a short list protects the score).
  * Each eligible game is scored by three fitted models -- a logistic
    regression, a ridge regression on log future visits, and a gradient
    boosting ensemble -- combined through their percentile ranks inside
    the snapshot.  The features reward growth that looks durable: a
    smooth log-linear trajectory, a high favorites share and long
    sessions, and they discount one-day spikes.
  * Trajectory slopes are shrunk by n_active / (n_active + 3): a slope
    estimated from a handful of days is mostly noise, and trusting it
    at face value buries exactly the young launches that later break
    out.

The fitted constants live in model.json beside this file.  Standard
library only; the program is deterministic.
"""

import bisect
import json
import math
import os
import statistics

ELIGIBLE_LIMIT = 25000        # games at or above this many visits sit out
TARGET = 100000               # the breakout line, in visits
DRIFT_GATE = 0.84             # under this drift: expect no breakout at all
QUIET_UNDER = 0.97            # drift under this (and over the gate): quiet
VIRAL_OVER = 1.15             # drift at or over this: viral
HOW_MANY = {"quiet": 3, "normal": 7, "viral": 10}
SHRINK_K = 3.0                # slope reliability shrinkage constant


def _model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# the week, read off the established games
# ---------------------------------------------------------------------------

def _drift(games):
    """Median late/early daily ratio of the established games."""
    ratios = []
    for game in games:
        if game["visits"] < ELIGIBLE_LIMIT:
            continue
        daily = game["daily_visits"]
        early = sum(daily[:3]) / 3.0
        late = sum(daily[-3:]) / 3.0
        if early > 0:
            ratios.append(late / early)
    if not ratios:
        return None, 0
    return statistics.median(ratios), len(ratios)


def _regime(drift, n_established):
    """(regime name, gated?) -- gated means: answer with the empty list."""
    if drift is None or n_established < 5:
        return "normal", False
    if drift < DRIFT_GATE:
        return "silent", True
    if drift < QUIET_UNDER:
        return "quiet", False
    if drift < VIRAL_OVER:
        return "normal", False
    return "viral", False


# ---------------------------------------------------------------------------
# one game's features
# ---------------------------------------------------------------------------

def _fit_line(ys):
    """Least squares over x = 0..len(ys)-1: slope, residual RMS, t-stat."""
    n = len(ys)
    if n < 2:
        return 0.0, 0.0, 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    if sxx == 0:
        return 0.0, 0.0, 0.0
    slope = sum((i - mx) * (y - my) for i, y in enumerate(ys)) / sxx
    base = my - slope * mx
    resid = math.sqrt(sum((y - (base + slope * i)) ** 2
                          for i, y in enumerate(ys)) / n)
    t_stat = slope / (resid / math.sqrt(sxx)) if resid > 1e-12 else 0.0
    return slope, resid, t_stat


def _features(game, drift_value, level_percentile):
    daily = [float(v) for v in game["daily_visits"]]
    visits = float(game["visits"])
    fav_share = float(game["favorites"]) / visits if visits > 0 else 0.0
    session = float(game["avg_session_min"])
    age = float(game["days_since_release"])

    active = [v for v in daily if v > 0]
    n_active = len(active)
    trust = n_active / (n_active + SHRINK_K) if n_active else 0.0

    last3 = sum(daily[-3:]) / len(daily[-3:])
    last7 = sum(daily[-7:]) / len(daily[-7:])

    logged = [math.log1p(v) for v in active]
    slope, resid, t_stat = _fit_line(logged)
    if n_active >= 3:
        tail = logged[-(max(2, (n_active + 1) // 2)):]
        recent, _r, _t = _fit_line(tail)
    else:
        recent = slope
    slope *= trust
    recent *= trust
    t_stat = max(-8.0, min(8.0, t_stat)) * trust

    if n_active:
        med = statistics.median(active)
        consistency = sum(1 for v in active if v > med) / n_active
    else:
        consistency = 0.5
    consistency = (consistency - 0.5) * trust

    mid = len(daily) // 2
    first = sum(daily[:mid]) / max(mid, 1)
    second = sum(daily[mid:]) / max(len(daily) - mid, 1)
    half_ratio = math.log((second + 1.0) / (first + 1.0))

    week = daily[-7:]
    spike = max(week) / sum(week) if sum(week) > 0 else 0.0

    need = math.log(max(TARGET - visits, 1.0) / (30.0 * max(last3, 0.5)))
    need = max(-6.0, min(6.0, need))

    return [
        math.log1p(last3),
        math.log1p(last7),
        slope,
        t_stat,
        resid,
        recent,
        half_ratio,
        fav_share,
        session,
        fav_share * 50.0 + session / 5.0,
        slope * fav_share * 20.0,
        slope * session / 5.0,
        math.log1p(visits),
        math.log(max(age, 1.0)),
        need,
        drift_value,
        consistency,
        spike,
        float(n_active),
        level_percentile,
        1.0 if age <= 14.0 else 0.0,
    ]


def _snapshot_features(games):
    """Feature rows and ids for the eligible games of one snapshot."""
    drift, n_est = _drift(games)
    drift_value = drift if drift is not None else 1.0
    pool = [g for g in games if g["visits"] < ELIGIBLE_LIMIT]
    levels = sorted(sum(g["daily_visits"][-3:]) / len(g["daily_visits"][-3:])
                    for g in pool)
    ids, rows = [], []
    for game in pool:
        last3 = sum(game["daily_visits"][-3:]) / len(game["daily_visits"][-3:])
        if len(levels) > 1:
            pct = bisect.bisect_left(levels, last3) / (len(levels) - 1)
        else:
            pct = 0.5
        ids.append(game["id"])
        rows.append(_features(game, drift_value, pct))
    return ids, rows, drift, n_est


# ---------------------------------------------------------------------------
# the three scorers and their blend
# ---------------------------------------------------------------------------

def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _linear(weights, row):
    return weights[0] + sum(w * x for w, x in zip(weights[1:], row))


def _tree_value(nodes, binned):
    idx = 0
    while "v" not in nodes[idx]:
        node = nodes[idx]
        idx = node["l"] if binned[node["f"]] <= node["b"] else node["r"]
    return nodes[idx]["v"]


def _gbm_score(gbm, rate, row):
    edges = gbm["edges"]
    binned = [bisect.bisect_left(edges[j], row[j]) for j in range(len(row))]
    total = gbm["init"]
    for tree in gbm["trees"]:
        total += rate * _tree_value(tree, binned)
    return total


def _percentile_ranks(values):
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    order = sorted(range(n), key=lambda i: (values[i], i))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = ((i + j) / 2.0) / (n - 1)
        i = j + 1
    return ranks


def _rank_snapshot(model, games):
    """The ranked pick list for one snapshot."""
    ids, rows, drift, n_est = _snapshot_features(games)
    regime, gated = _regime(drift, n_est)
    if gated or not ids:
        return []
    means, sds = model["means"], model["sds"]
    zrows = [[(row[j] - means[j]) / sds[j] for j in range(len(means))]
             for row in rows]
    log_scores = [_sigmoid(_linear(model["logistic"], z)) for z in zrows]
    ridge_scores = [_linear(model["ridge"], z) for z in zrows]
    gbm_scores = [_gbm_score(model["gbm"], model["gbm_rate"], z)
                  for z in zrows]
    a = _percentile_ranks(log_scores)
    b = _percentile_ranks(ridge_scores)
    c = _percentile_ranks(gbm_scores)
    blended = [0.25 * a[i] + 0.25 * b[i] + 0.50 * c[i]
               for i in range(len(ids))]
    order = sorted(range(len(ids)), key=lambda i: (-blended[i], ids[i]))
    return [ids[i] for i in order[:HOW_MANY[regime]]]


# ---------------------------------------------------------------------------
# files in, files out
# ---------------------------------------------------------------------------

def _process_file(model, in_path, out_path):
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    picks = _rank_snapshot(model, snapshot.get("games", []))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))
        fh.write("\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    model = _model()
    names = sorted(name for name in os.listdir(in_dir)
                   if name.endswith(".in"))
    for name in names:
        _process_file(model,
                      os.path.join(in_dir, name),
                      os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main()
