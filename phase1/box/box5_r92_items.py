#!/usr/bin/env python3
"""R92 (box5, round 6): ITEM DYNAMICS, taste-free columns for the Russ-YANG rg frames (no vectors, no user-item affinity).
For every rg frame (val: train_<c>_{day,first}_1737676800 c = d1-3 + score_1737676800_val_0; final: train_<c>_{day,first}_1737936000
c = d4-6 + score_1737936000_eval_0; rowids / events from box1's r84v_* / r84s_* frames) and its cutoff c, from data strictly < c only:
  impression log = train rows with e_ts < c (item, user, ts, click); all-click log = those clicks + train/eval history entries with
  h_ts < c, deduped on (user, item, ts) (as box/box5_j40d_cols.py). Asserted: every log time < c, every scored event time >= c.
Per item at c:  imp / clk / Beta-shrunk CTR (m 20 toward the global CTR) in the last 1 / 6 / 24 / 72 h and all-time; all-click counts in
  the same windows; momentum (log ratios 6h-vs-72h CTR, 24h-vs-72h/3 impressions and all-clicks); hours since first / last impression and
  first / last click; share of its clicks from new users (<= 4 clicks so far, shrunk); CTR among the scored user's activity tier (tiers by
  the user's impressions < c: 0 / 1-20 / 21-100 / 100+; 24 h, 72 h, all-time; shrunk toward the item's own CTR).
Per row: those + item age at the event time (age + (t - c)), hours from c to the event, within-event pct ranks and deviations from the
  event mean of the main ones. Output OUTD/r92_<c>_<t>_<e>.parquet (rowid + float32 cols) = r7_rg_lgbx.py's --extra r92 naming.
  MODE=val FR=../box5_dl/r84r/x OUTD=box/work/box5_r92 python box/box5_r92_items.py
"""
import glob
import os
import re
import time

import numpy as np
import polars as pl

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE, FR, OUTD = os.environ["MODE"], os.environ["FR"], os.environ.get("OUTD", "box/work/box5_r92"); os.makedirs(OUTD, exist_ok=True)
NI, NU, H, M = 50000, 54456, 3600, 20.0
SC = 1737676800 if MODE == "val" else 1737936000
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
r_ts = T["e_ts"][T["r_ev"]]; r_item = T["r_item"].astype(np.int64); r_user = T["r_user"].astype(np.int64); r_click = T["r_click"].astype(np.int8)
hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]].astype(np.int64)
ck = r_click == 1
AU, AI, AT = np.r_[hu, r_user[ck]], np.r_[hi, r_item[ck]], np.r_[ht, r_ts[ck].astype(np.int64)]
d = pl.DataFrame({"u": AU, "i": AI, "t": AT}).unique(); AU, AI, AT = (d[c].to_numpy() for c in ("u", "i", "t")); del d
trid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
assert len(trid) == len(r_item), "train.csv rows != train.npz rows"
src = pl.concat([pl.DataFrame({"rowid": trid, "src": np.zeros(len(trid), np.int8), "idx": np.arange(len(trid))}),
                 pl.DataFrame({"rowid": E["r_rowid"].astype(str), "src": np.ones(len(E["r_rowid"]), np.int8), "idx": np.arange(len(E["r_rowid"]))})])
say(f"{MODE}: impression log {len(r_item):,} train rows, all-click log {len(AT):,} deduped (u,i,t)")
WINS = (1, 6, 24, 72)
shr = lambda c, n, p: (c + M * p) / (n + M)


def item_table(c):
    m = r_ts < c; it, us, ts, cl = r_item[m], r_user[m], r_ts[m].astype(np.int64), r_click[m]
    a = AT < c; ai, au, at_ = AI[a], AU[a], AT[a]
    assert ts.max() < c and at_.max() < c
    p0 = cl.mean(); F = {}
    for w in WINS + (0,):
        k = ts >= c - w * H if w else np.ones(len(ts), bool); ka = at_ >= c - w * H if w else np.ones(len(at_), bool); nm = f"{w}h" if w else "all"
        imp = np.bincount(it[k], minlength=NI).astype(np.float64); clk = np.bincount(it[k], weights=cl[k], minlength=NI)
        F[f"imp_{nm}"] = imp; F[f"clk_{nm}"] = clk; F[f"ctr_{nm}"] = shr(clk, imp, p0); F[f"aclk_{nm}"] = np.bincount(ai[ka], minlength=NI).astype(np.float64)
    F["mom_ctr"] = np.log(F["ctr_6h"] / F["ctr_72h"]); F["mom_imp"] = np.log((F["imp_24h"] + 1) / (F["imp_72h"] / 3 + 1))
    F["mom_aclk"] = np.log((F["aclk_24h"] + 1) / (F["aclk_72h"] / 3 + 1))
    def first_last(items, times):
        fi = np.full(NI, np.nan); la = np.full(NI, np.nan)
        o = np.argsort(times, kind="stable"); s_i, s_t = items[o], times[o]
        u, f_ix = np.unique(s_i, return_index=True); fi[u] = (c - s_t[f_ix]) / H
        u2, l_ix = np.unique(s_i[::-1], return_index=True); la[u2] = (c - s_t[::-1][l_ix]) / H
        return fi, la
    F["age_imp_h"], F["since_imp_h"] = first_last(it, ts); F["age_clk_h"], F["since_clk_h"] = first_last(ai, at_)
    # share of the item's clicks made by new users (<= 4 clicks before that click, all-click log order)
    o = np.lexsort((at_, au)); su = au[o]; rank = np.arange(len(su)) - np.searchsorted(su, su, side="left")
    new = np.empty(len(su), bool); new[o] = rank < 4
    nc = np.bincount(ai[new], minlength=NI).astype(np.float64); s0 = new.mean()
    F["new_share"] = (nc + 10 * s0) / (F["aclk_all"] + 10)
    # activity tiers by the user's impressions < c
    uimp = np.bincount(us, minlength=NU); tier_of = np.digitize(uimp, [1, 21, 101])
    G = {}
    for w in (24, 72, 0):
        k = ts >= c - w * H if w else np.ones(len(ts), bool); key = it[k] * 4 + tier_of[us[k]]
        imp = np.bincount(key, minlength=NI * 4).reshape(NI, 4).astype(np.float64); clk = np.bincount(key, weights=cl[k], minlength=NI * 4).reshape(NI, 4)
        base = F["ctr_all"][:, None]; G[f"gctr_{w}h" if w else "gctr_all"] = (clk + M * base) / (imp + M)
    return F, G, tier_of


def frames():
    fs = sorted(glob.glob(f"{FR}/*train_*_{SC}.parquet")) + glob.glob(f"{FR}/*score_{SC}_*.parquet")
    assert len(fs) == 7, fs
    for f in fs:
        b = re.sub(r"^r84[sv]_", "", os.path.basename(f))[:-8]
        if b.startswith("train_"):
            _, c, t, e = b.split("_"); yield f, int(c), f"{c}_{t}_{e}"
        else:
            _, s, t, e = b.split("_"); yield f, int(s), f"{s}_{t}_{e}"


cache = {}
for f, c, fid in frames():
    fr = pl.read_parquet(f, columns=["rowid", "event"])
    j = fr.join(src, on="rowid", how="left"); assert j["src"].null_count() == 0, f"{fid}: rowids not in train.csv / eval"
    s, ix = j["src"].to_numpy(), j["idx"].to_numpy()
    item = np.where(s == 0, r_item[np.minimum(ix, len(r_item) - 1)], E["r_item"][np.minimum(ix, len(E["r_item"]) - 1)]).astype(np.int64)
    user = np.where(s == 0, r_user[np.minimum(ix, len(r_user) - 1)], E["r_user"][np.minimum(ix, len(E["r_user"]) - 1)]).astype(np.int64)
    tt = np.where(s == 0, r_ts[np.minimum(ix, len(r_ts) - 1)], E["e_ts"][E["r_ev"]][np.minimum(ix, len(E["r_ev"]) - 1)]).astype(np.int64)
    assert tt.min() >= c, f"{fid}: a scored event lies before its cutoff"
    if c not in cache:
        cache = {c: item_table(c)}
    F, G, tier_of = cache[c]; tier = tier_of[user]
    out = {k: v[item] for k, v in F.items()}
    for k, v in G.items():
        out[k] = v[item, tier]
    out["u_tier"] = tier.astype(np.float64); out["dt_cut_h"] = (tt - c) / H; out["age_at_t_h"] = out["age_imp_h"] + out["dt_cut_h"]
    df = pl.DataFrame({"event": j["event"].to_numpy(), **{k: v.astype(np.float32) for k, v in out.items()}})
    rk = ["ctr_24h", "ctr_72h", "ctr_all", "imp_24h", "aclk_24h", "mom_imp", "mom_aclk", "gctr_72h", "gctr_all", "new_share", "since_clk_h"]
    df = df.with_columns([pl.col(k).rank("average").over("event").cast(pl.Float32).alias(f"{k}_rk") for k in rk]
                         + [(pl.col(k) - pl.col(k).mean().over("event")).cast(pl.Float32).alias(f"{k}_dev") for k in ("ctr_24h", "ctr_72h", "gctr_72h", "mom_aclk")])
    df = df.drop("event").rename(lambda x: f"r92_{x}")
    res = pl.concat([fr.select("rowid"), df], how="horizontal")
    o = f"{OUTD}/r92_{fid}.parquet"; res.write_parquet(o)
    say(f"R92_OK {fid}: {len(res):,} rows x {res.width - 1} cols, cutoff {c}, NaN share {float(np.isnan(df.to_numpy()).mean()):.3f} -> {o}")
