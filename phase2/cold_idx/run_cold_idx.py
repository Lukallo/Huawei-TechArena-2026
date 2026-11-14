"""Issue #105: index-weighted cold fallback, per phase2/cold_idx/PREREG.md.
python phase2/cold_idx/run_cold_idx.py DATA_DIR OUT_DIR"""
import json
import sys
import zlib

import numpy as np
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
B, K, PR = 400, 20, 300.0
fb = pd.read_csv(D + "/feedback_long.csv")
fb["day"] = pd.to_datetime(fb.timestamp, unit="s").dt.day
fb = fb.drop_duplicates(["event_id", "itemID"])                      # pooled slate: an item once per slate
ev = fb.groupby("event_id").agg(t=("timestamp", "first"), c=("clicked", "max"), u=("user_id", "first"),
                                day=("day", "first")).reset_index().sort_values(["t", "event_id"]).reset_index(drop=True)
items = pd.Index(fb.itemID.unique())
fb["ii"] = items.get_indexer(fb.itemID)
NI = len(items)
users = pd.Index(ev.u.unique())
ev["ui"] = users.get_indexer(ev.u)
crc = np.array([zlib.crc32(str(u).encode()) for u in users], np.int64)
t80 = ev.t.iloc[int(0.8 * len(ev))]
rng0 = np.random.default_rng(0)
hold = set(users[rng0.random(len(users)) < 0.2])
splits = {
    "S1 6->7": (ev.day == 6, ev.day == 7),
    "S2 6-7->8": (ev.day <= 7, ev.day == 8),
    "S3 80/20": (ev.t < t80, ev.t >= t80),
    "S4 user-holdout d6 (secondary)": ((ev.day == 6) & ~ev.u.isin(hold), (ev.day == 6) & ev.u.isin(hold)),
}


def fit_scores(fe, ff):
    """fe: fit events (sorted by time); ff: fit long rows. Returns dict arm -> item score."""
    idx = fe.groupby("u").cumcount().to_numpy()                       # events strictly before, fit data only
    w_true = np.sqrt(idx + 1.0)
    w_shuf = np.random.default_rng(0).permutation(w_true)
    sc = {}
    ffc = ff[ff.clicked == 1]
    clk = np.bincount(ffc.ii, minlength=NI).astype(float)
    imp = np.bincount(ff.ii, minlength=NI).astype(float)
    sc["a pop7 (shipped)"] = clk                                       # recent == all (fit <= 2 days); ties random
    m = clk.sum() / imp.sum()
    sc["b cold_k CTR p300"] = (clk + PR * m) / (imp + PR)
    for name, w in (("idx", w_true), ("shuf", w_shuf)):
        we = pd.Series(w, index=fe.event_id.values)
        wl = we.reindex(ff.event_id.values).to_numpy()
        cw = np.bincount(ff.ii, weights=wl * ff.clicked.to_numpy(), minlength=NI)
        iw = np.bincount(ff.ii, weights=wl, minlength=NI)
        mw = cw.sum() / iw.sum()
        pw = PR * w.mean()
        sc[("c idx-pop" if name == "idx" else "e-pop shuffled-idx")] = cw
        sc[("d idx-CTR p300" if name == "idx" else "e-ctr shuffled-idx")] = (cw + pw * mw) / (iw + pw)
    return sc


def two_way(vals, uix, iix, base_key, B, seed):
    """vals: dict arm -> (vector per row, item index per row). Paired diffs vs base, two-way Poisson bootstrap."""
    r = np.random.default_rng(seed)
    nu, ni = uix.max() + 1, NI
    out = {k: [] for k in vals}
    for _ in range(B):
        wu = r.poisson(1.0, nu).astype(float)
        wi = r.poisson(1.0, ni).astype(float)
        b = vals[base_key]
        wb = wu[uix] * wi[b[1]]
        wb = wb * ~np.isnan(b[0])
        mb = (wb * np.nan_to_num(b[0])).sum() / max(wb.sum(), 1e-9)
        for k, (v, it) in vals.items():
            w = wu[uix] * wi[it] * ~np.isnan(v)
            out[k].append((w * np.nan_to_num(v)).sum() / max(w.sum(), 1e-9) - mb)
    return {k: float(np.std(v)) for k, v in out.items()}


res = {}
for sname, (fm, tm) in splits.items():
    fe = ev[fm.to_numpy()]
    te = ev[tm.to_numpy()]
    ff = fb[fb.event_id.isin(fe.event_id)]
    tf = fb[fb.event_id.isin(te.event_id)].merge(te[["event_id", "ui"]], on="event_id")
    sc = fit_scores(fe, ff)
    # slate_acc on clicked test slates, ties split evenly
    tc = tf[tf.event_id.isin(te.event_id[te.c == 1])].sort_values("event_id")
    eid = tc.event_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(eid[1:] != eid[:-1]) + 1]
    clicked_item = tc.ii.to_numpy()[tc.clicked.to_numpy() == 1]
    uix_s = tc.ui.to_numpy()[starts]
    acc = {}
    for k, s in sc.items():
        v = s[tc.ii.to_numpy()]
        mx = np.maximum.reduceat(v, starts)
        mxr = np.repeat(mx, np.diff(np.r_[starts, len(v)]))
        top = v >= mxr - 1e-12
        ntop = np.add.reduceat(top.astype(float), starts)
        hit = np.add.reduceat((top & (tc.clicked.to_numpy() == 1)).astype(float), starts)
        acc[k] = (hit / ntop, clicked_item)
    se_acc = two_way(acc, uix_s, None, "a pop7 (shipped)", B, 1)
    # offer CTR: test-side validity window from display; realised item CTR on the test side
    first = tf.groupby("ii").timestamp.min().reindex(range(NI)).to_numpy()
    last = tf.groupby("ii").timestamp.max().reindex(range(NI)).to_numpy()
    tim = np.bincount(tf.ii, minlength=NI).astype(float)
    tcl = np.bincount(tf.ii, weights=tf.clicked.to_numpy().astype(float), minlength=NI)
    rctr = np.where(tim > 0, tcl / np.maximum(tim, 1), np.nan)
    tt = te.t.to_numpy()
    tu = te.ui.to_numpy()
    offer = {}
    for k, s in sc.items():
        spread = k.startswith(("b", "d", "e-ctr"))
        order = np.argsort(-s, kind="stable")[:3000]
        V = (first[order][None, :] <= tt[:, None]) & (last[order][None, :] >= tt[:, None])  # rows x 3000
        if spread:
            cs = np.cumsum(V, 1, dtype=np.int16)
            nv = np.minimum(cs[:, -1], K)
            want = np.where(nv > 0, crc[tu] % np.maximum(nv, 1), 0) + 1        # the want-th valid item
            pos = np.argmax(cs >= want[:, None], 1)
        else:
            pos = np.argmax(V, 1)
        o = order[pos]
        offer[k] = (rctr[o], o)
    se_off = two_way(offer, tu, None, "a pop7 (shipped)", B, 2)
    res[sname] = {"n_clicked_slates": int(len(starts)), "n_events": int(len(te)),
                  "arms": {k: {"slate_acc": float(acc[k][0].mean()),
                               "d_acc": float(acc[k][0].mean() - acc["a pop7 (shipped)"][0].mean()),
                               "se_acc": se_acc[k],
                               "offer_ctr": float(np.nanmean(offer[k][0])),
                               "d_offer": float(np.nanmean(offer[k][0]) - np.nanmean(offer["a pop7 (shipped)"][0])),
                               "se_offer": se_off[k], "n_offer_items": int(len(np.unique(offer[k][1])))}
                           for k in sc}}
    # isolated index effects d-b, c-a already; d-b and controls vs their bases
    db = {"d": acc["d idx-CTR p300"], "b": acc["b cold_k CTR p300"], "e": acc["e-ctr shuffled-idx"]}
    sdb = two_way(db, uix_s, None, "b", B, 3)
    res[sname]["d_minus_b"] = {"diff": float(db["d"][0].mean() - db["b"][0].mean()), "se": sdb["d"],
                               "ctrl_diff": float(db["e"][0].mean() - db["b"][0].mean()), "ctrl_se": sdb["e"]}
    print(sname, json.dumps(res[sname], indent=0), flush=True)

json.dump(res, open(OUT + "/cold_idx_results.json", "w"), indent=1)
