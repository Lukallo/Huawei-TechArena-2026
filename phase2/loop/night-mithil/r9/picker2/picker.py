#!/usr/bin/env python3
"""Round-4 residual picker (rule PREREG.md). The base is the shipped rule's picks (r3c = L1: most recent valid past
click, cold = most-clicked). A LightGBM binary P(click | item on the pooled slate) scores a shortlist per row (the
user's valid past clicks + the top-N most-clicked valid items); the row's pick switches from the base to the model's
best only when p(best) - p(base) > tau.  At tau = inf the output is the base, byte for byte.
  python picker.py table   INPUT_DIR BASE.csv OUT.parquet [LABELS.csv]   candidate table (+ on_slate/clicked)
  python picker.py recall  TABLE.parquet                                 direction 3: recall / oracle vs base
  python picker.py select  TABLE.parquet                                 user split on the train round -> tau
  python picker.py apply   TRAIN_TABLE TEST_TABLE BASE.csv TAU OUT.csv   fit on all train, override base on test"""
import sys, os, json, zlib
import numpy as np, pandas as pd

N_POP = 5
FEATS = ["is_past", "is_base", "n_clk", "h_since_clk", "clk_idx", "u_idx_now", "clk_idx_gap", "shows_since",
         "ui_shows", "reclicked", "n_valid_past", "h_since_u_event", "u_events", "pop_rank", "it_clicks",
         "it_clicks_24h", "it_ctr", "h_valid_left", "h_round", "row_j"]


def rd(inp, stem):
    p = os.path.join(inp, stem + ".parquet")
    return pd.read_parquet(p) if os.path.exists(p) else pd.read_csv(os.path.join(inp, stem + ".csv"))


def table(inp, base_csv, out, lab=None):
    W0 = json.load(open(os.path.join(inp, "round_config.json")))["window"][0]
    x = rd(inp, "x_pred")[["rowid", "user_id", "timestamp"]].astype({"rowid": str, "user_id": str})
    x = x.sort_values(["user_id", "timestamp", "rowid"]); x["row_j"] = x.groupby("user_id").cumcount()
    cat = rd(inp, "catalog").astype({"itemID": str})
    cat["vf"] = pd.to_numeric(cat.valid_from, errors="coerce").fillna(-np.inf)
    cat["vt"] = pd.to_numeric(cat.valid_to, errors="coerce").fillna(np.inf)
    fb = rd(inp, "feedback_long")[["event_id", "user_id", "timestamp", "itemID", "clicked"]]
    fb = fb.astype({"user_id": str, "itemID": str, "event_id": str})
    t_end = int(fb.timestamp.max())
    # user event index (0-based, by time) at each event
    ev = fb.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]].sort_values(["user_id", "timestamp", "event_id"])
    ev["eidx"] = ev.groupby("user_id").cumcount()
    ue = ev.groupby("user_id").agg(u_events=("eidx", "size"), u_last_ts=("timestamp", "max"))
    fb = fb.merge(ev[["event_id", "eidx"]], on="event_id")
    clk = fb[fb.clicked == 1]
    ui = clk.groupby(["user_id", "itemID"]).agg(n_clk=("timestamp", "size"), last_ts=("timestamp", "max"),
                                                 clk_idx=("eidx", "max")).reset_index()
    sh = fb.groupby(["user_id", "itemID"]).size().rename("ui_shows").reset_index()
    after = fb[["user_id", "itemID", "timestamp", "clicked"]].merge(ui[["user_id", "itemID", "last_ts"]], on=["user_id", "itemID"])
    ss = after[(after.timestamp > after.last_ts) & (after.clicked == 0)].groupby(["user_id", "itemID"]).size().rename("shows_since").reset_index()
    ui = ui.merge(ss, how="left", on=["user_id", "itemID"]).fillna({"shows_since": 0})
    it = fb.groupby("itemID").clicked.agg(["sum", "size"]); g = fb.clicked.mean()
    itf = pd.DataFrame({"it_clicks": it["sum"], "it_ctr": (it["sum"] + 20 * g) / (it["size"] + 20)})
    itf["it_clicks_24h"] = clk[clk.timestamp >= t_end - 86400].groupby("itemID").size()
    itf = itf.fillna({"it_clicks_24h": 0})
    # candidates: valid past clicks
    pc = x.merge(ui, on="user_id").merge(cat[["itemID", "vf", "vt"]], on="itemID")
    pc = pc[(pc.vf <= pc.timestamp) & (pc.timestamp < pc.vt)].assign(is_past=1)
    # candidates: top-N most-clicked items valid at the row time (from the top 40)
    top = itf.sort_values("it_clicks", ascending=False).head(40).reset_index()[["itemID"]]
    top["pop_rank"] = np.arange(len(top)); top = top.merge(cat[["itemID", "vf", "vt"]], on="itemID")
    pp = x[["rowid", "user_id", "timestamp", "row_j"]].merge(top, how="cross")
    pp = pp[(pp.vf <= pp.timestamp) & (pp.timestamp < pp.vt)].sort_values(["rowid", "pop_rank"])
    pp = pp[pp.groupby("rowid").cumcount() < N_POP]
    base = pd.read_csv(base_csv, dtype=str).rename(columns={"itemID": "base"})
    bb = x[["rowid", "user_id", "timestamp", "row_j"]].merge(base, on="rowid").rename(columns={"base": "itemID"}).merge(cat[["itemID", "vf", "vt"]], on="itemID")
    T = pd.concat([pc, pp, bb]).drop_duplicates(["rowid", "itemID"])
    T = T.drop(columns=["n_clk", "last_ts", "clk_idx", "shows_since", "is_past", "pop_rank"], errors="ignore")
    T = T.merge(ui, how="left", on=["user_id", "itemID"]).merge(sh, how="left", on=["user_id", "itemID"])
    T = T.merge(top[["itemID", "pop_rank"]], how="left", on="itemID").merge(itf, how="left", left_on="itemID", right_index=True)
    T = T.merge(ue, how="left", left_on="user_id", right_index=True).merge(base, on="rowid")
    T["is_past"] = T.n_clk.notna().astype(np.int8); T["is_base"] = (T.itemID == T.base).astype(np.int8)
    T["h_since_clk"] = (T.timestamp - T.last_ts) / 3600; T["reclicked"] = (T.n_clk >= 2).astype(np.int8)
    T["u_idx_now"] = T.u_events.fillna(0); T["clk_idx_gap"] = T.u_idx_now - T.clk_idx
    T["n_valid_past"] = T.groupby("rowid").is_past.transform("sum")
    T["h_since_u_event"] = (T.timestamp - T.u_last_ts) / 3600; T["h_valid_left"] = np.minimum((T.vt - T.timestamp) / 3600, 24 * 14)
    T["h_round"] = (T.timestamp - W0) / 3600
    T = T.fillna({"ui_shows": 0, "pop_rank": 99, "it_clicks": 0, "it_clicks_24h": 0, "it_ctr": g, "u_events": 0})
    if lab:
        L = pd.read_csv(lab, dtype={"user_id": str, "itemID": str, "event_id": str})
        e = L.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]].merge(
            x[~x.duplicated(["user_id", "timestamp"], keep=False)][["rowid", "user_id", "timestamp"]], on=["user_id", "timestamp"])
        L = L.merge(e[["event_id", "rowid"]], on="event_id").drop_duplicates(["rowid", "itemID"])
        T = T.merge(L[["rowid", "itemID", "clicked"]].assign(on_slate=1), how="left", on=["rowid", "itemID"])
        T["on_slate"] = T.on_slate.fillna(0).astype(np.int8); T["clicked"] = T.clicked.fillna(0).astype(np.int8)
        rc = L.groupby("rowid").clicked.max(); T["row_clicked"] = T.rowid.map(rc).fillna(0).astype(np.int8)
        T["win_item"] = T.rowid.map(L[L.clicked == 1].drop_duplicates("rowid").set_index("rowid").itemID)
    T["uh"] = T.user_id.map(lambda s: zlib.crc32(s.encode()) & 1).astype(np.int8)
    T[[c for c in T.columns if c not in ("vf", "vt", "last_ts", "u_last_ts")]].to_parquet(out)
    print(f"table {out}: {len(T):,} (row, item) pairs, {T.rowid.nunique():,} rows, {T.is_past.mean():.1%} past-click "
          f"candidates, base on table {T.is_base.sum():,}, mean shortlist {len(T)/T.rowid.nunique():.1f}")


def recall(tp):
    T = pd.read_parquet(tp); R = T.groupby("rowid").agg(rc=("row_clicked", "max"), uh=("uh", "first"))
    hit = T[T.clicked == 1].groupby("rowid").size() > 0
    basewin = T[(T.is_base == 1) & (T.clicked == 1)].rowid.unique()
    on_slate_any = T[T.on_slate == 1].groupby("rowid").size()
    c = R.rc == 1; n = c.sum()
    print(f"rows {len(R):,}, clicked rows {n:,} ({c.mean():.1%})")
    print(f"  recall: clicked item in shortlist      {R.index[c].isin(hit[hit].index).mean():.3f}")
    print(f"  base wins (pick = clicked)             {R.index[c].isin(basewin).mean():.3f}")
    print(f"  oracle gap (shortlist hit, base miss)  {(R.index[c].isin(hit[hit].index) & ~R.index[c].isin(basewin)).mean():.3f}")
    print(f"  rows with >= 2 shortlist items on slate {(on_slate_any >= 2).sum() / len(R):.3f}")


def fit(T, seed=0):
    import lightgbm as lgb
    D = T[T.on_slate == 1]
    m = lgb.train(dict(objective="binary", num_leaves=15, min_data_in_leaf=100, learning_rate=0.05, feature_fraction=0.8,
                       bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbosity=-1, seed=seed, num_threads=4),
                  lgb.Dataset(D[FEATS], D.clicked), 300)
    return m


def picks(T, m, tau):
    T = T.assign(p=m.predict(T[FEATS]))
    pb = T[T.is_base == 1].drop_duplicates("rowid").set_index("rowid").p
    best = T.sort_values(["rowid", "p"], ascending=[True, False]).drop_duplicates("rowid").set_index("rowid")
    over = (best.p - best.index.map(pb).astype(float).fillna(-1)) > tau
    return best.itemID.where(over), over


def h2h(T, alt):
    """realised head-to-head vs base on rows where both picks are on the slate and differ (user bootstrap SE)."""
    on = set(zip(T.rowid[T.on_slate == 1], T.itemID[T.on_slate == 1]))
    R = T.drop_duplicates("rowid").set_index("rowid")[["base", "win_item", "user_id", "uh", "row_clicked"]].copy()
    R["alt"] = alt.reindex(R.index); R = R[R.alt.notna() & (R.alt != R.base)]
    m = np.array([(r, a) in on and (r, b) in on for r, a, b in zip(R.index, R.alt, R.base)], bool); R = R[m]
    d = (R.alt == R.win_item).astype(float) - (R.base == R.win_item).astype(float)
    if len(R) == 0:
        return dict(n=0)
    uu, inv = np.unique(R.user_id, return_inverse=True); s = np.bincount(inv, d); c = np.bincount(inv)
    rng = np.random.default_rng(0); bs = []
    for _ in range(500):
        w = rng.poisson(1.0, len(uu)); bs.append((w * s).sum() / max((w * c).sum(), 1))
    hv = [d[R.uh.values == k].mean() if (R.uh.values == k).any() else np.nan for k in (0, 1)]
    return dict(n=len(R), diff=float(d.mean()), se=float(np.std(bs)), z=float(d.mean() / max(np.std(bs), 1e-9)),
                hA=float(hv[0]), hB=float(hv[1]), gain_rows=float(d.sum()))


TAUS = [0.0, 0.02, 0.05, 0.1, 0.2, np.inf]


def select(tp):
    T = pd.read_parquet(tp); best = (0.0, np.inf)
    for tr_h in (0, 1):
        m = fit(T[T.uh == tr_h]); V = T[T.uh != tr_h]
        for tau in TAUS[:-1]:
            alt, over = picks(V, m, tau); r = h2h(V, alt)
            print(f"  train half {tr_h} -> half {1-tr_h}  tau {tau:<5} overrides {over.mean():6.2%}  h2h {json.dumps({k: round(v, 4) for k, v in r.items()})}")
    print("tau rule (PREREG): the tau with the largest summed gain_rows over both directions, among taus with diff > 0 in both")


def apply(train_tp, test_tp, base_csv, tau, out):
    m = fit(pd.read_parquet(train_tp)); T = pd.read_parquet(test_tp)
    alt, over = picks(T, m, float(tau))
    b = pd.read_csv(base_csv, dtype=str); b["itemID"] = b.rowid.map(alt).fillna(b.itemID)
    b.to_csv(out, index=False)
    warm = T.groupby("rowid").is_past.max()
    print(f"apply tau {tau}: overrides {over.sum():,} rows = {over.mean():.2%} (warm rows {over[warm[warm == 1].index].mean():.2%}) -> {out}")
    if "on_slate" in T:
        print("  h2h vs base:", json.dumps({k: round(v, 4) for k, v in h2h(T, alt).items()}))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    {"table": table, "recall": recall, "select": select, "apply": apply}[cmd](*a)
