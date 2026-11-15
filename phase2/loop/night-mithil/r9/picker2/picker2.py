#!/usr/bin/env python3
"""Round-4 picker v2 (rule PREREG.md): picker.py's shortlist and override, but trained IN-ROUND and with scale-free
features. Pair (d -> d+1): train on the game rows of day d (cut-d input: history < day d, labels of day d), test on the
rows of days >= d+1 (cut-(d+1) input: history < day d+1). Base = L1 picks (r4fast, Luka's L1 config) on each cut.
  python picker2.py tables ROOT PREFIX DAYS LABELS     builds ROOT/PREFIXc{d}/t.parquet for d in DAYS (needs L1.csv there)
  python picker2.py select ROOT PREFIX DAYS            tau grid on pairs (d -> d+1)
  python picker2.py blind  ROOT PREFIX DAYS TAU        one run, fixed tau, report per pair"""
import sys, os, json
import numpy as np, pandas as pd
import picker as P
BASE = os.environ.get("PICKER_BASE", "L1")   # base rule: L1 (default) or MDE (amendment 1)

FEATS = ["is_past", "is_base", "n_clk", "h_since_clk", "reclicked", "shows_since", "ui_shows", "n_valid_past",
         "h_since_u_event", "h_valid_left", "h_round", "row_j", "pop_rank",
         "rk_recent", "rk_clkidx", "it_share", "it24_share", "it_rank_row", "ctr_rel", "clkidx_rel"]
TAUS = [0.02, 0.05, 0.1, 0.2]


def scale_free(T):
    g = T.groupby("rowid")
    T["rk_recent"] = g.h_since_clk.rank(method="min")                 # 1 = most recent click (NaN for non-past)
    T["rk_clkidx"] = g.clk_idx.rank(method="min", ascending=False)    # 1 = latest-index click
    T["it_share"] = T.it_clicks / g.it_clicks.transform("sum").clip(lower=1)
    T["it24_share"] = T.it_clicks_24h / g.it_clicks_24h.transform("sum").clip(lower=1)
    T["it_rank_row"] = g.it_clicks.rank(method="min", ascending=False)
    T["ctr_rel"] = T.it_ctr / g.it_ctr.transform("mean")
    T["clkidx_rel"] = T.clk_idx / T.u_idx_now.clip(lower=1)           # where in the user's life the click sat
    return T


def path(root, pre, d):
    return os.path.join(root, f"{pre}c{d}")


def tables(root, pre, days, lab):
    for d in map(int, days.split(",")):
        p = path(root, pre, d); P.table(p, os.path.join(p, f"{BASE}.csv"), os.path.join(p, "t.parquet" if BASE == "L1" else f"t_{BASE}.parquet"), lab)


def load(root, pre, d, train):
    T = scale_free(pd.read_parquet(os.path.join(path(root, pre, d), "t.parquet" if BASE == "L1" else f"t_{BASE}.parquet")))
    W0 = json.load(open(os.path.join(path(root, pre, d), "round_config.json")))["window"][0]
    return T[T.timestamp < W0 + 86400] if train else T


def fit(T, seed=0):
    import lightgbm as lgb
    D = T[T.on_slate == 1]
    return lgb.train(dict(objective="binary", num_leaves=15, min_data_in_leaf=100, learning_rate=0.05, feature_fraction=0.8,
                          bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbosity=-1, seed=seed, num_threads=4),
                     lgb.Dataset(D[FEATS], D.clicked), 300)


def run(root, pre, days, taus):
    ds = list(map(int, days.split(","))); out = {}
    for a, b in zip(ds[:-1], ds[1:]):
        tr, te = load(root, pre, a, True), load(root, pre, b, False); m = fit(tr)
        te = te.assign(p=m.predict(te[FEATS])); warm = te.groupby("rowid").is_past.max()
        for tau in taus:
            pb = te[te.is_base == 1].drop_duplicates("rowid").set_index("rowid").p
            best = te.sort_values(["rowid", "p"], ascending=[True, False]).drop_duplicates("rowid").set_index("rowid")
            over = (best.p - best.index.map(pb).astype(float)) > tau
            alt = best.itemID.where(over); r = P.h2h(te, alt)
            r.update(over=float(over.mean()), over_warm=float(over[warm[warm == 1].index].mean()), train_rows=int(tr.rowid.nunique()))
            out[(a, b, tau)] = r
            print(f"  {pre} pair {a}->{b} tau {tau:<4} overrides {r['over']:6.2%} (warm {r['over_warm']:6.2%})  "
                  + json.dumps({k: round(v, 4) for k, v in r.items() if k in ("n", "diff", "se", "z", "hA", "hB", "gain_rows")}), flush=True)
    return out


def select(root, pre, days):
    out = run(root, pre, days, TAUS); ok = []
    for tau in TAUS:
        rs = [v for (a, b, t), v in out.items() if t == tau]
        if all(r.get("n", 0) > 0 and r["diff"] > 0 and r["over_warm"] <= 0.10 for r in rs):
            ok.append((sum(r["gain_rows"] for r in rs), tau))
    print("tau (PREREG: max summed gain among taus with diff > 0 and warm overrides <= 10 % on every pair):",
          max(ok)[1] if ok else "none -> DEAD")


def blind(root, pre, days, tau):
    run(root, pre, days, [float(tau)])


if __name__ == "__main__":
    {"tables": tables, "select": select, "blind": blind}[sys.argv[1]](*sys.argv[2:])
