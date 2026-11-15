"""Round-3 policy r3c (Luka's laptop, 15 Nov). Fast (~10-20 s at 400k rows), pandas/numpy only.
Per x_pred row:
  warm users (a past click valid at the row time):
    L = the user's distinct clicked items valid at the row time, most recent click first;
    BURNT_SKIP: drop items re-shown after their last click without a click (if others remain);
    PHASE_MIN : inside the rotation, keep only items whose last click was at user event index >= PHASE_MIN (if any remain);
    offer L[j mod min(K, len(L))], j = the row's 0-based position among the user's x_pred rows in time order.
    K = 1 is the plain anchor (most recent valid past click).
  cold users (no valid past click): the highest smoothed click-lift item valid at the row time, skipping items the
    user was shown without clicking; fallback = any valid catalogue item.
WARM_RULE 'eb' (Adarsh, #160): among valid past clicks pick max (k+kappa*mu)/(n+kappa), n/k = re-shows/re-clicks after
  the first click, mu/kappa fitted on the feedback by beta-binomial ML; ties -> most recent. Overrides K/BURNT_SKIP.
Settings: config.json {"settings": {...}} next to this file, or env SOLUTION_<KEY>."""
import os, json, time
import numpy as np
from math import lgamma
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = {"K": 1, "BURNT_SKIP": 1, "PHASE_MIN": 0, "PRIOR_N": 50.0, "COLD_TOP": 500, "REPEAT_RECLICKED": 1, "COLD_RULE": "lift", "WARM_RULE": ""}


def _settings():
    s = dict(SETTINGS)
    try:
        p = os.path.join(HERE, "config.json")
        if os.path.exists(p):
            s.update(json.load(open(p)).get("settings", {}))
    except Exception:
        pass
    for k, v in list(s.items()):
        e = os.environ.get("SOLUTION_" + k)
        if e is not None:
            try:
                s[k] = type(v)(float(e)) if isinstance(v, (int, float)) else e
            except Exception:
                pass
    return s


def _load(d):
    p = os.path.join(d, "feedback_long.parquet")
    fb = pd.read_parquet(p, columns=["event_id", "user_id", "timestamp", "itemID", "clicked"]) if os.path.exists(p) \
        else pd.read_csv(os.path.join(d, "feedback_long.csv"), usecols=["event_id", "user_id", "timestamp", "itemID", "clicked"])
    p = os.path.join(d, "x_pred.parquet")
    x = pd.read_parquet(p) if os.path.exists(p) else pd.read_csv(os.path.join(d, "x_pred.csv"))
    cat = pd.read_csv(os.path.join(d, "catalog.csv")).drop_duplicates("itemID")
    x["rowid"] = x["rowid"].astype(str)
    return fb, x, cat


def _picks(data_dir, s):
    fb, x, cat = _load(data_dir)
    vf = dict(zip(cat.itemID, cat.valid_from)); vt = dict(zip(cat.itemID, cat.valid_to))
    fb["clicked"] = fb["clicked"].fillna(0).astype(int)
    # user event index
    ev = fb[["event_id", "user_id", "timestamp"]].drop_duplicates("event_id").sort_values(["timestamp", "event_id"])
    ev["idx"] = ev.groupby("user_id").cumcount()
    fb = fb.merge(ev[["event_id", "idx"]], on="event_id", how="left")
    # ---- cold ranking by smoothed click-lift (expected clicks from the global rate at each event index) ----
    base = fb.groupby(fb.idx.clip(upper=60)).clicked.mean()
    fb["e"] = base.reindex(fb.idx.clip(upper=60)).values
    g = fb.groupby("itemID").agg(c=("clicked", "sum"), e=("e", "sum"))
    p0 = 1.0
    g["lift"] = (g["c"] + s["PRIOR_N"] * fb.clicked.mean()) / (g["e"] + s["PRIOR_N"] * fb.clicked.mean())
    g = g[g.index.isin(vf)].sort_values("c" if str(s.get("COLD_RULE")) == "clicks" else "lift", ascending=False)
    rank_items = g.index.values[: int(s["COLD_TOP"])]
    rf = np.array([vf[i] for i in rank_items]); rt = np.array([vt[i] for i in rank_items])
    cat_items = cat.itemID.values; cvf = cat.valid_from.values; cvt = cat.valid_to.values
    # ---- past clicks per (user,item): last click time/index, burnt flag ----
    cl = fb[fb.clicked == 1]
    last = cl.sort_values("timestamp").groupby(["user_id", "itemID"]).agg(lt=("timestamp", "last"), li=("idx", "last"), nc=("clicked", "size")).reset_index()
    last = last[last.itemID.isin(vf)]
    if int(s["BURNT_SKIP"]):
        sh = fb[fb.clicked == 0][["user_id", "itemID", "timestamp"]].merge(last[["user_id", "itemID", "lt"]], on=["user_id", "itemID"])
        b = sh[sh["timestamp"] > sh["lt"]][["user_id", "itemID"]].drop_duplicates()
        last = last.merge(b.assign(burnt=1), on=["user_id", "itemID"], how="left")
        last["burnt"] = last.burnt.fillna(0).astype(int)
    else:
        last["burnt"] = 0
    EB = str(s.get("WARM_RULE", "")) == "eb"
    if EB:
        fc = cl.groupby(["user_id", "itemID"]).timestamp.min().rename("ft").reset_index()
        rs = fb[["user_id", "itemID", "timestamp", "clicked"]].merge(fc, on=["user_id", "itemID"])
        rs = rs[rs["timestamp"] > rs["ft"]]
        nk = rs.groupby(["user_id", "itemID"]).clicked.agg(n="size", k="sum").reset_index()
        mu = float(nk.k.sum()) / max(float(nk.n.sum()), 1.0) if len(nk) else 0.07
        mu = min(max(mu, 1e-3), 0.999)
        pr = nk.groupby(["n", "k"]).size().reset_index(name="w")
        lg = np.vectorize(lgamma)
        def _ll(kap):
            A, B = kap * mu, kap * (1 - mu); n_, k_ = pr.n.values.astype(float), pr.k.values.astype(float)
            return float((pr.w.values * (lg(A + k_) + lg(B + n_ - k_) - lg(A + B + n_) - lg(A) - lg(B) + lg(A + B))).sum())
        kap = max(range(1, 301), key=_ll) if len(pr) else 50
        last = last.merge(nk, on=["user_id", "itemID"], how="left")
        last["n"] = last.n.fillna(0); last["k"] = last.k.fillna(0)
        last["p"] = (last.k + kap * mu) / (last.n + kap)
        print(f"[r3eb] WARM_RULE eb: mu {mu:.4f} kappa {kap} user-items with re-shows {len(nk)}", flush=True)
    else:
        last["p"] = 0.0
    last = last.sort_values(["user_id", "lt"], ascending=[True, False])
    last["vf"] = last.itemID.map(vf).values; last["vt"] = last.itemID.map(vt).values
    U = {u: (gg.itemID.values, gg.vf.values, gg.vt.values, gg.burnt.values.astype(bool), (gg.li.values >= s["PHASE_MIN"]), gg.nc.values, gg.p.values)
         for u, gg in last.groupby("user_id", sort=False)}
    # shown-not-clicked per user (for cold users who have feedback)
    shown = fb[fb.clicked == 0].groupby("user_id").itemID.agg(set).to_dict() if len(fb) else {}
    # ---- rows ----
    x = x.sort_values(["user_id", "timestamp", "rowid"]).reset_index(drop=True)
    x["j"] = x.groupby("user_id").cumcount()
    K = max(1, int(s["K"]))
    users = x.user_id.values; ts = x.timestamp.values; js = x.j.values
    out = np.empty(len(x), dtype=object)
    for r in range(len(x)):
        u, t = users[r], ts[r]
        pick = None
        if u in U:
            its, a, bb, burnt, ph, nc, pp = U[u]
            v = (a <= t) & (t < bb)
            if v.any() and EB:
                iv = np.flatnonzero(v)
                pick = its[iv[np.argmax(pp[iv])]]
            elif v.any():
                m = v.copy()
                if burnt.any():
                    m2 = m & ~burnt
                    if m2.any():
                        m = m2
                rr = int(s["REPEAT_RECLICKED"]) and K > 1 and nc[np.argmax(m)] >= 2   # top valid item was re-clicked: lock-in, repeat it
                if K > 1 and not rr:
                    m3 = m & ph
                    if m3.any():
                        m = m3
                    L = its[m]
                    pick = L[js[r] % min(K, len(L))]
                else:
                    pick = its[np.argmax(m)]
        if pick is None:
            ok = (rf <= t) & (t < rt)
            sh = shown.get(u)
            if sh and ok.any():
                idx = np.flatnonzero(ok)
                for i in idx[:50]:
                    if rank_items[i] not in sh:
                        pick = rank_items[i]; break
            if pick is None:
                if ok.any():
                    pick = rank_items[np.argmax(ok)]
                else:
                    ok2 = (cvf <= t) & (t < cvt)
                    pick = cat_items[np.argmax(ok2)] if ok2.any() else cat_items[0]
        out[r] = pick
    return pd.DataFrame({"rowid": x.rowid.values, "itemID": out})


def predict(data_dir, batch_size=256):
    s = _settings()
    res = _picks(data_dir, s)
    res = res.drop_duplicates("rowid")
    for i in range(0, len(res), batch_size):
        ch = res.iloc[i:i + batch_size]
        yield list(zip(ch.rowid.astype(str), ch.itemID.astype(str)))


if __name__ == "__main__":
    import sys
    d = sys.argv[1]
    t0 = time.time()
    rows = [p for b in predict(d, 100000) for p in b]
    el = time.time() - t0
    res = pd.DataFrame(rows, columns=["rowid", "itemID"])
    fb, x, cat = _load(d)
    c = cat.set_index("itemID"); m = res.merge(x, on="rowid")
    ok = (c.valid_from.reindex(m.itemID).values <= m.timestamp.values) & (m.timestamp.values < c.valid_to.reindex(m.itemID).values)
    print("settings", _settings())
    print("time %.1fs rows %d unique %d all-valid %s rowids-match %s distinct items %d" % (el, len(res), res.rowid.nunique(), bool(ok.all()), set(res.rowid) == set(x.rowid), res.itemID.nunique()))
    if len(sys.argv) > 2:
        res.to_csv(sys.argv[2], index=False)
