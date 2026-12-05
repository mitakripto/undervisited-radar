"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads each snapshot in the input directory (one ``<id>.in`` JSON file per
case, as the program/v1 harness mounts it), and writes the mirrored
``<id>.out`` answer: a ranked list of at most 10 eligible game ids
(visits < 25,000) predicted to reach 100,000 visits within 30 days,
or an empty list when the snapshot looks like a no-breakout week.

Approach: the week kind is read off the platform drift of established
games; candidates are scored by models fitted on the kit's practice
snapshots, rewarding clean, durable growth over raw spikes.
"""

import json
import math
import os
import statistics as st

ELIGIBLE_MAX = 25000
TARGET = 100000
SHRINK_K = 3.0  # trajectory-feature shrinkage constant (see game_features)


def _fit(xs, ys):
    """Least-squares line over (x, log y) points: (slope, resid_std, t_stat)."""
    if len(xs) < 3:
        return 0.0, 0.0, 0.0
    mx = st.mean(xs)
    my = st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if not sxx:
        return 0.0, 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    base = my - slope * mx
    resid = [y - (base + slope * x) for x, y in zip(xs, ys)]
    rsd = st.pstdev(resid) if len(resid) > 1 else 0.0
    se = rsd / math.sqrt(sxx)
    return slope, rsd, (slope / se if se > 0 else 0.0)


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def snapshot_drift(games):
    """Median recent/early daily ratio over established (>= 25k) games."""
    ratios = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            d = [float(x) for x in g["daily_visits"]]
            if len(d) >= 6:
                ratios.append((st.mean(d[-3:]) + 1.0) / (st.mean(d[:3]) + 1.0))
    return st.median(ratios) if ratios else 1.0


def game_features(g, drift, pct_last3):
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    age = g["days_since_release"]
    active = d[-min(n, age):] if age < n else d[:]
    nz = [(i, v) for i, v in enumerate(active) if v > 0]
    xs = [i for i, _ in nz]
    ys = [math.log(v) for _, v in nz]
    slope, resid, tstat = _fit(xs, ys)
    half = max(2, len(nz) // 2)
    slope_recent, _, _ = _fit(xs[-half:], ys[-half:])
    # Reliability shrinkage: a slope fitted on a handful of active days is
    # mostly noise, so trajectory estimates are pulled toward neutral by
    # n/(n+K). A 3-day-old launch's "decline" then counts for little,
    # while a 14-day trend keeps ~82% of its weight. (LOSO-validated.)
    shrink = len(nz) / (len(nz) + SHRINK_K)
    slope = _clip(slope * shrink, -0.3, 0.5)
    slope_recent = _clip(slope_recent * shrink, -0.3, 0.5)
    tstat = tstat * shrink
    last3 = st.mean(d[-3:])
    last7 = st.mean(d[-7:])
    prev7 = st.mean(d[-14:-7]) if n >= 14 else st.mean(d[:max(1, n - 7)])
    visits = g["visits"]
    fav = g["favorites"] / max(1, visits)
    sess = g["avg_session_min"]
    ups = sum(1 for a, b in zip(active, active[1:]) if b > a)
    cons = ups / max(1, len(active) - 1)
    return [
        math.log1p(last3),                                  # log_last3
        slope,                                              # slope
        _clip(tstat, -6.0, 6.0),                            # tstat
        resid,                                              # resid
        slope_recent,                                       # slope_recent
        math.log((last7 + 5.0) / (prev7 + 5.0)),            # ratio_7
        fav,                                                # fav
        sess,                                               # sess
        fav * 100.0 + sess / 10.0,                          # quality
        math.log1p(visits),                                 # log_visits
        math.log1p(age),                                    # log_age
        math.log(max(1.0, (TARGET - visits) / max(1.0, 30.0 * last3))),  # need_flat
        drift,                                              # drift
        slope * fav * 10.0,                                 # slope_x_fav
        slope * sess / 20.0,                                # slope_x_sess
        cons,                                               # cons
        max(d) / max(1.0, sum(d[-7:])),                     # spike_share
        math.log1p(len(nz)),                                # n_active
        pct_last3,                                          # pct_last3
        1.0 if age <= 14 else 0.0,                          # young
    ]


def _load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    bot = os.environ.get("MAKEFUN_BOT_DIR")
    for base in (here, bot or "", "."):
        if not base:
            continue
        path = os.path.join(base, "model.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
    return None


MODEL = _load_model()

# Blend of within-snapshot percentile ranks (leave-one-snapshot-out tuned).
W_LOGREG = 0.25
W_RIDGE = 0.25
W_GBM = 0.50
DRIFT_GATE = 0.84  # below this the week is treated as a no-breakout week


def _sigmoid(z):
    if z < -30.0:
        return 0.0
    if z > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def _bin_of(edges, v):
    b = 0
    for e in edges:
        if v > e:
            b += 1
        else:
            break
    return b


def _tree_value(node, xb):
    while isinstance(node, list):
        node = node[2] if xb[node[0]] <= node[1] else node[3]
    return node


def model_scores(feats):
    """Three raw scores per game: (breakout prob, log-future, gbm prob)."""
    mu = MODEL["mu"]
    sd = MODEL["sd"]
    lw = MODEL["logreg_w"]
    rw = MODEL["ridge_w"]
    edges = MODEL["gbm_edges"]
    out = []
    for f in feats:
        z = [(f[j] - mu[j]) / sd[j] for j in range(len(f))]
        p_log = _sigmoid(MODEL["logreg_b"] + sum(lw[j] * z[j] for j in range(len(z))))
        future = MODEL["ridge_ybar"] + sum(rw[j] * z[j] for j in range(len(z)))
        xb = [_bin_of(edges[j], f[j]) for j in range(len(f))]
        zg = MODEL["gbm_f0"] + MODEL["gbm_lr"] * sum(
            _tree_value(t, xb) for t in MODEL["gbm_trees"])
        out.append((p_log, future, _sigmoid(zg)))
    return out


def _percentiles(values, ids):
    order = sorted(range(len(values)), key=lambda i: (values[i], ids[i]))
    pct = [0.0] * len(values)
    for rank, i in enumerate(order):
        pct[i] = rank / max(1, len(values) - 1)
    return pct


def rank_snapshot(games):
    """Return the ranked list of predicted breakout ids for one snapshot."""
    drift = snapshot_drift(games)
    elig = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    if not elig or MODEL is None:
        return []
    if drift < DRIFT_GATE:
        # No-breakout regime: an empty list is the only scoring answer,
        # and no practice no-breakout week held a candidate anywhere near
        # strong enough to overrule the drift signal.
        return []
    by_level = sorted(elig, key=lambda g: st.mean(g["daily_visits"][-3:]))
    pct = {g["id"]: i / max(1, len(by_level) - 1) for i, g in enumerate(by_level)}
    feats = [game_features(g, drift, pct[g["id"]]) for g in elig]
    raw = model_scores(feats)
    ids = [g["id"] for g in elig]
    p1 = _percentiles([r[0] for r in raw], ids)
    p2 = _percentiles([r[1] for r in raw], ids)
    p3 = _percentiles([r[2] for r in raw], ids)
    scored = sorted(
        ((W_LOGREG * p1[i] + W_RIDGE * p2[i] + W_GBM * p3[i], ids[i])
         for i in range(len(ids))),
        key=lambda t: (-t[0], t[1]),
    )
    if drift >= 1.15:
        k = 10
    elif drift >= 0.95:
        k = 7
    else:
        # Quiet weeks hold only 2-4 breakouts; the DCG denominator grows
        # with the pick count, so extra speculative picks mostly dilute
        # the score. Concentrating on the top 3 scored better in
        # leave-one-snapshot-out validation than 6 picks.
        k = 3
    return [gid for _, gid in scored[:k]]


def answer_for_snapshot(games):
    return {"ranked": rank_snapshot(games)}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        path = os.path.join(in_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            games = snap["games"]
            ans = answer_for_snapshot(games)
        except Exception:
            ans = {"ranked": []}
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
