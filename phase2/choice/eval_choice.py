"""#95 L1 stage 1: within-slate choice model (LightGBM lambdarank) vs decayed CTR on held-out 8 Jan round-1 slates.
See PREREG.md.   usage: python phase2/choice/eval_choice.py ROUND_INPUT_DIR [--seeds 0,1,2] [--boot 1000]"""
import argparse
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

DAY = 86400
D6 = 1736121600          # 6 Jan 2025 00:00 UTC
D7, D8, D9 = D6 + DAY, D6 + 2 * DAY, D6 + 3 * DAY
N_PRIOR, TAU_H = 20.0, 48.0
ITEM_F = ["ctr", "dctr", "log_imp", "log_clk", "hours_seen"]
USER_F = ["u_log_clk", "u_log_imp"]
UI_F = ["ui_shown", "ui_clicked"]
FEATS = ITEM_F + USER_F + UI_F


def long_events(path):
    fb = pd.read_json(path, lines=True, convert_dates=False, dtype={"event_id": str, "user_id": str})
    lg = fb[["event_id", "user_id", "timestamp", "displayed_items", "clicked_item"]].explode("displayed_items")
    lg = lg.dropna(subset=["displayed_items"]).rename(columns={"displayed_items": "item"})
    lg["clicked"] = (lg["item"] == lg["clicked_item"]).astype(int)
    return lg.drop(columns="clicked_item").reset_index(drop=True)


def features(stats, target, t_end):
    """As-of features for target rows from the stats window only."""
    w = np.exp(-(t_end - stats["timestamp"].to_numpy(float)) / (TAU_H * 3600))
    s = stats.assign(w=w, wc=w * stats["clicked"])
    it = s.groupby("item").agg(imp=("clicked", "size"), clk=("clicked", "sum"), sw=("w", "sum"), swc=("wc", "sum"),
                               first=("timestamp", "min"))
    g, gw = it["clk"].sum() / it["imp"].sum(), it["swc"].sum() / it["sw"].sum()
    it["ctr"] = (it["clk"] + N_PRIOR * g) / (it["imp"] + N_PRIOR)
    it["dctr"] = (it["swc"] + N_PRIOR * gw) / (it["sw"] + N_PRIOR)
    it["log_imp"], it["log_clk"] = np.log1p(it["imp"]), np.log1p(it["clk"])
    us = s.groupby("user_id").agg(u_imp=("clicked", "size"), u_clk=("clicked", "sum"))
    us["u_log_imp"], us["u_log_clk"] = np.log1p(us["u_imp"]), np.log1p(us["u_clk"])
    ui = s.groupby(["user_id", "item"]).agg(ui_shown=("clicked", "size"), ui_clicked=("clicked", "sum"))
    X = target.merge(it[["ctr", "dctr", "log_imp", "log_clk", "first"]], left_on="item", right_index=True, how="left")
    X = X.merge(us[["u_log_imp", "u_log_clk", "u_clk"]], left_on="user_id", right_index=True, how="left")
    X = X.merge(ui, left_on=["user_id", "item"], right_index=True, how="left")
    X["ctr"] = X["ctr"].fillna(g); X["dctr"] = X["dctr"].fillna(gw)                 # unseen item: the prior
    for c in ("log_imp", "log_clk", "u_log_imp", "u_log_clk", "u_clk", "ui_shown", "ui_clicked"):
        X[c] = X[c].fillna(0.0)
    X["hours_seen"] = (X["timestamp"] - X["first"]) / 3600.0                       # NaN = never seen
    return X.drop(columns="first")


def clicked_slates(lg, lo, hi):
    d = lg[(lg["timestamp"] >= lo) & (lg["timestamp"] < hi)]
    ce = d.groupby("event_id")["clicked"].max()
    return d[d["event_id"].isin(ce[ce == 1].index)].sort_values(["timestamp", "event_id"]).reset_index(drop=True)


def fit_rank(X, feats, seed, shuffle=False):
    X = X.copy()
    if shuffle:                                                   # control: the pick moved to a random slate item
        rng = np.random.default_rng(100 + seed)
        X["clicked"] = 0
        pick = X.groupby("event_id").apply(lambda g: rng.choice(g.index), include_groups=False)
        X.loc[pick.values, "clicked"] = 1
    ev = X["event_id"].drop_duplicates().tolist()
    cut = set(ev[int(len(ev) * 0.75):])                          # last quarter of 7 Jan by time: early stop
    va = X["event_id"].isin(cut)

    def ds(m):
        part = X[m]
        grp = part.groupby("event_id", sort=False).size().to_numpy()
        return lgb.Dataset(part[feats], part["clicked"], group=grp, free_raw_data=False)

    params = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [1], "num_leaves": 31, "learning_rate": 0.05,
              "min_data_in_leaf": 50, "feature_fraction": 0.9, "seed": seed, "verbose": -1}
    tr, vd = ds(~va), ds(va)
    m = lgb.train(params, tr, 2000, valid_sets=[vd], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def peruser(T, score, uidx, nU):
    """Within-slate AUC numerators/denominators per user (clicked item vs every other slate item)."""
    s = pd.Series(score, index=T.index)
    xc = s[T["clicked"] == 1].groupby(T.loc[T["clicked"] == 1, "event_id"]).first()
    o = T[T["clicked"] == 0]
    xo = s[o.index].to_numpy(); xcc = o["event_id"].map(xc).to_numpy()
    win = np.where(xcc > xo, 1.0, np.where(xcc == xo, 0.5, 0.0))
    u = uidx[o.index]
    return np.bincount(u, win, nU), np.bincount(u, None, nU).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    t0 = time.time()
    lg = long_events(os.path.join(a.input_dir, "feedback.jsonl"))
    Xtr = features(lg[(lg.timestamp >= D6) & (lg.timestamp < D7)], clicked_slates(lg, D7, D8), D7)
    Xte = features(lg[(lg.timestamp >= D6) & (lg.timestamp < D8)], clicked_slates(lg, D8, D9), D8)
    print(f"train 7 Jan: {Xtr.event_id.nunique():,} clicked slates, {len(Xtr):,} rows; "
          f"test 8 Jan: {Xte.event_id.nunique():,} slates, {len(Xte):,} rows ({time.time() - t0:.0f}s)", flush=True)

    S = {"dctr_alone": Xte["dctr"].to_numpy(), "ctr_alone": Xte["ctr"].to_numpy()}
    variants = {"CHOICE": FEATS, "CHOICE_no_user": ITEM_F + UI_F, "CHOICE_no_ui": ITEM_F + USER_F}
    imp = None
    for name, feats in variants.items():
        sc = []
        for sd in seeds:
            m = fit_rank(Xtr, feats, sd)
            sc.append(m.predict(Xte[feats]))
            if name == "CHOICE" and sd == seeds[0]:
                imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda z: -z[1])
                print(f"  CHOICE seed {sd}: best_iter {m.best_iteration}", flush=True)
        S[name] = np.mean(sc, 0)
    S["CONTROL_shuffled"] = np.mean([fit_rank(Xtr, FEATS, sd, shuffle=True).predict(Xte[FEATS]) for sd in seeds], 0)

    ukeys = pd.Index(sorted(Xte.user_id.unique()))
    uidx = ukeys.get_indexer(Xte.user_id)
    nU = len(ukeys)
    R = {k: peruser(Xte, v, uidx, nU) for k, v in S.items()}
    us = np.flatnonzero(R["dctr_alone"][1] > 0)
    W = np.random.default_rng(1).multinomial(len(us), np.ones(len(us)) / len(us), size=a.boot)
    bt = {k: (W @ w[us]) / (W @ t[us]) for k, (w, t) in R.items()}
    print(f"held-out 8 Jan clicked slates {Xte.event_id.nunique():,}, users {len(us):,}")
    for k, (w, t) in R.items():
        print(f"  {k:16s} AUC {w[us].sum() / t[us].sum():.4f}")

    def cmp(x, y):
        d = bt[x] - bt[y]
        print(f"  {x} - {y}: {d.mean():+.4f} +- {d.std():.4f} (z {d.mean() / max(d.std(), 1e-12):.1f})")
        return d.mean(), d.std()

    print("DECISION")
    dm, ds_ = cmp("CHOICE", "dctr_alone")
    cm, cs = cmp("CONTROL_shuffled", "dctr_alone")
    ok = dm >= 0.005 and dm >= 2 * ds_ and cm <= 2 * cs
    print(f"  => {'PASS' if ok else 'FAIL'} (gain >= +0.005 and >= 2 SE: {dm >= 0.005 and dm >= 2 * ds_}; "
          f"control not above baseline by > 2 SE: {cm <= 2 * cs})")
    print("REPORTED ONLY")
    cmp("dctr_alone", "ctr_alone"); cmp("CHOICE_no_user", "dctr_alone"); cmp("CHOICE_no_ui", "dctr_alone")
    cmp("CHOICE", "CHOICE_no_user")
    print("  feature gain (CHOICE, seed 0): " + ", ".join(f"{f} {g:.0f}" for f, g in imp))
    uclk = Xte.groupby("user_id")["u_clk"].first().reindex(ukeys).to_numpy()
    for lab_, msk in (("0 clicks", uclk == 0), ("1-5", (uclk >= 1) & (uclk <= 5)), ("6+", uclk >= 6)):
        sel = np.flatnonzero(msk & (R["dctr_alone"][1] > 0))
        row = ", ".join(f"{k} {R[k][0][sel].sum() / max(R[k][1][sel].sum(), 1):.4f}"
                        for k in ("dctr_alone", "CHOICE"))
        print(f"  users with {lab_} in stats ({len(sel)}): {row}")


if __name__ == "__main__":
    main()
