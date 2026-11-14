#!/usr/bin/env python3
"""#95 L1 stage 2: conditional-logit choice model over pooled slates (LightGBM, custom softmax-per-event objective),
with decayed CTR as a fixed offset (init_score = k log dctr). Features are as-of the event's UTC day (PREREG.md).

Library use (eval_choice2.py): load_events, day_of, build, fit_k, fit, margin.
CLI (fit on every pooled day, for shipping behind the switch; NOT the gate):
  python phase2/pooled_choice/train_choice.py --pooled P.jsonl [--history H.jsonl ...] --out model_dir [--seeds 0,1,2]
"""
import argparse
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

DAY = 86400
N_PRIOR, TAU_H = 20.0, 48.0
ITEM_F = ["ctr", "dctr", "log_imp", "log_clk", "log_dimp", "mult_mean", "hours_seen"]
USER_F = ["u_log_clk", "u_log_imp"]
EVENT_F = ["slate_size"]
FEATS = ITEM_F + USER_F + EVENT_F
PARAMS = {"num_leaves": 31, "learning_rate": 0.05, "min_data_in_leaf": 50, "feature_fraction": 0.9,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "num_threads": 4}
MAX_ROUNDS, PATIENCE = 1000, 50


# ---------------------------------------------------------------------------------------------- data

def load_events(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows.extend(json.loads(line) for line in f)
    ev = pd.DataFrame(rows)
    need = {"event_id", "user_id", "timestamp", "items", "mult", "slate_size", "chosen"}
    miss = need - set(ev.columns)
    if miss:
        raise SystemExit(f"!! {paths}: not make_pooled.py output (missing {sorted(miss)})")
    if "ours" not in ev.columns:
        ev["ours"] = None
    ev = ev.drop_duplicates("event_id").sort_values(["timestamp", "event_id"]).reset_index(drop=True)
    return ev


def day_of(ts):
    return np.asarray(ts, np.int64) // DAY * DAY


def explode(ev):
    """Per (event, slate item) rows: event_id, user_id, timestamp, item, mult, slate_size, clicked, is_ours."""
    lg = ev[["event_id", "user_id", "timestamp", "items", "mult", "slate_size", "chosen", "ours"]]
    lg = lg.explode(["items", "mult"]).rename(columns={"items": "item"})
    lg["mult"] = lg["mult"].astype(float)
    lg["clicked"] = (lg["item"] == lg["chosen"]).astype(int)
    lg["is_ours"] = (lg["item"] == lg["ours"]).astype(int)
    return lg.drop(columns=["chosen", "ours"]).reset_index(drop=True)


def features(stats, target, t_end):
    """As-of features for target rows from the stats rows (all with timestamp < t_end)."""
    assert len(stats) == 0 or stats["timestamp"].max() < t_end, "leak: stats row at/after the cut"
    w = np.exp(-(t_end - stats["timestamp"].to_numpy(float)) / (TAU_H * 3600))
    s = stats.assign(w=w, wc=w * stats["clicked"])
    it = s.groupby("item").agg(imp=("clicked", "size"), clk=("clicked", "sum"), sw=("w", "sum"), swc=("wc", "sum"),
                               first=("timestamp", "min"), mult_mean=("mult", "mean"))
    g = it["clk"].sum() / max(it["imp"].sum(), 1)
    gw = it["swc"].sum() / max(it["sw"].sum(), 1e-12)
    it["ctr"] = (it["clk"] + N_PRIOR * g) / (it["imp"] + N_PRIOR)
    it["dctr"] = (it["swc"] + N_PRIOR * gw) / (it["sw"] + N_PRIOR)
    it["log_imp"], it["log_clk"], it["log_dimp"] = np.log1p(it["imp"]), np.log1p(it["clk"]), np.log1p(it["sw"])
    us = s.groupby("user_id").agg(u_imp=("clicked", "size"), u_clk=("clicked", "sum"))
    us["u_log_imp"], us["u_log_clk"] = np.log1p(us["u_imp"]), np.log1p(us["u_clk"])
    X = target.merge(it[["ctr", "dctr", "log_imp", "log_clk", "log_dimp", "mult_mean", "first"]],
                     left_on="item", right_index=True, how="left")
    X = X.merge(us[["u_log_imp", "u_log_clk", "u_clk"]], left_on="user_id", right_index=True, how="left")
    X["ctr"] = X["ctr"].fillna(g if g > 0 else 0.05)
    X["dctr"] = X["dctr"].fillna(gw if gw > 0 else 0.05)
    for c in ("log_imp", "log_clk", "log_dimp", "u_log_imp", "u_log_clk", "u_clk"):
        X[c] = X[c].fillna(0.0)
    X["mult_mean"] = X["mult_mean"].fillna(1.0)
    X["hours_seen"] = (X["timestamp"] - X["first"]) / 3600.0               # NaN = never seen
    return X.drop(columns="first")


def build(hist_ev, pool_ev, days, clicked_only=True):
    """Feature rows for the pooled events on `days` (UTC day starts); stats per day = every event before that day."""
    allv = pd.concat([hist_ev, pool_ev], ignore_index=True).drop_duplicates("event_id")
    lg_all = explode(allv)
    lg_pool = explode(pool_ev)
    lg_pool["day"] = day_of(lg_pool["timestamp"])
    if clicked_only:
        ce = pool_ev.loc[pool_ev["chosen"].notna(), "event_id"]
        lg_pool = lg_pool[lg_pool["event_id"].isin(set(ce))]
    out = []
    for d in days:
        tgt = lg_pool[lg_pool["day"] == d]
        if len(tgt):
            out.append(features(lg_all[lg_all["timestamp"] < d], tgt, d))
    X = pd.concat(out, ignore_index=True)
    return X.sort_values(["timestamp", "event_id"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- conditional logit

def group_index(eids):
    """eids contiguous per event -> (start offsets, group id per row)."""
    e = np.asarray(eids)
    starts = np.r_[0, np.flatnonzero(e[1:] != e[:-1]) + 1]
    gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(e)]))
    return starts, gid


def gsoftmax(s, starts, gid):
    m = np.maximum.reduceat(s, starts)[gid]
    ex = np.exp(s - m)
    return ex / np.add.reduceat(ex, starts)[gid]


def nll(s, y, starts, gid):
    p = gsoftmax(s, starts, gid)
    return float(-np.log(np.maximum(p[y == 1], 1e-15)).mean())


def fit_k(X):
    """1-D conditional logit on log dctr (Newton)."""
    starts, gid = group_index(X["event_id"].to_numpy())
    x = np.log(X["dctr"].to_numpy())
    y = X["clicked"].to_numpy()
    k = 1.0
    for _ in range(50):
        p = gsoftmax(k * x, starts, gid)
        mx = np.add.reduceat(p * x, starts)[gid]
        grad = float(((y - p) * x).sum())
        hess = float((p * (x - mx) ** 2).sum())
        step = grad / max(hess, 1e-9)
        k += step
        if abs(step) < 1e-6:
            break
    return k


def shuffle_picks(X, seed, k=None):
    """Control: each event's pick redrawn from the BASELINE model, p(i) ~ dctr_i^k (uniform if k is None). The
    redrawn picks carry the dctr signal and nothing else, so a model trained on them should tie DCTR: any gain over
    DCTR is manufactured by the harness."""
    starts, gid = group_index(X["event_id"].to_numpy())
    r = np.random.default_rng(1000 + seed)
    p = gsoftmax((k or 0.0) * np.log(X["dctr"].to_numpy()), starts, gid)
    cum = np.cumsum(p)
    base = np.r_[0.0, cum[starts[1:] - 1]]                       # cumulative mass before each event
    u = base + r.random(len(starts)) * (cum[np.r_[starts[1:], len(X)] - 1] - base)
    pick = np.minimum(np.searchsorted(cum, u), np.r_[starts[1:], len(X)] - 1)
    pick = np.maximum(pick, starts)
    X = X.copy()
    y = np.zeros(len(X), int)
    y[pick] = 1
    X["clicked"] = y
    return X


def fit(X, feats, seed, k=None, shuffle=False):
    """Softmax-per-event GBDT. k: offset scale on log dctr (None = no offset). Early stop on the last 25 % of
    events by time (held-out NLL). Returns (booster, best_iteration)."""
    if shuffle:
        X = shuffle_picks(X, seed, k)
    ev = X["event_id"].drop_duplicates().to_numpy()
    va = X["event_id"].isin(set(ev[int(len(ev) * 0.75):])).to_numpy()
    parts = {}
    for name, m in (("tr", ~va), ("va", va)):
        P = X[m]
        st, gi = group_index(P["event_id"].to_numpy())
        off = k * np.log(P["dctr"].to_numpy()) if k is not None else np.zeros(len(P))
        ds = lgb.Dataset(P[feats], P["clicked"].to_numpy().astype(float), init_score=off, free_raw_data=False)
        parts[name] = (ds, st, gi, P["clicked"].to_numpy())
    st_tr, gi_tr = parts["tr"][1], parts["tr"][2]

    def fobj(preds, data):
        y = data.get_label()
        p = gsoftmax(preds, st_tr, gi_tr)
        return p - y, np.maximum(p * (1 - p), 1e-6)

    st_va, gi_va, y_va = parts["va"][1], parts["va"][2], parts["va"][3]

    def feval(preds, data):
        return "cl_nll", nll(preds, y_va, st_va, gi_va), False

    params = dict(PARAMS, objective=fobj, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    tr, vd = parts["tr"][0], parts["va"][0]
    vd.reference = tr
    m = lgb.train(params, tr, MAX_ROUNDS, valid_sets=[vd], feval=feval,
                  callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    return m, m.best_iteration


def margin(model, X, feats, k=None):
    s = model.predict(X[feats], num_iteration=model.best_iteration)
    return s + (k * np.log(X["dctr"].to_numpy()) if k is not None else 0.0)


# ---------------------------------------------------------------------------------------------- CLI (ship-fit)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", required=True)
    ap.add_argument("--history", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    pool = load_events([a.pooled])
    hist = load_events(a.history) if a.history else pool.iloc[:0]
    days = sorted(set(day_of(pool["timestamp"])))
    X = build(hist, pool, days)
    k = fit_k(X)
    os.makedirs(a.out, exist_ok=True)
    meta = {"k": k, "feats": FEATS, "seeds": [], "n_events": int(X.event_id.nunique()), "days": [int(d) for d in days]}
    for sd in (int(s) for s in a.seeds.split(",")):
        m, it = fit(X, FEATS, sd, k=k)
        m.save_model(os.path.join(a.out, f"blend_seed{sd}.txt"), num_iteration=it)
        meta["seeds"].append({"seed": sd, "best_iter": it})
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
