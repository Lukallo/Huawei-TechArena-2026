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
WARM_RULE "missdecay" (round 4, default off ""): warm rows instead offer, among the user's valid past clicks, the item
  maximising num/(1+d*since) (num alone when <= 0), num = c - m*(shows - c); c = the user's clicks on it, shows = the
  user's events displaying it, since = those displays after its last click; tie -> most recent click. (m, d) =
  (warm_m, warm_d), or (warm_early_m, warm_early_d) for rows before min(x_pred time) + warm_early_h hours (0 = off).
  All feedback precedes x_pred, so the stats are static per (user, item). BURNT_SKIP/K/PHASE_MIN are ignored then.
CONS_W > 0 (round 4, default off): in the missdecay ranking add CONS_W * f, f = share of the user's GAME events
  (timestamp >= CONS_T0) whose pooled slate contained the item (rival-offer frequency). CONS_MODE "tie": instead,
  items scoring within CONS_EPS of the user's best score are re-ordered by f (then score, then recency).
NU_WINDOW_DAYS > 0: the cold ranking counts clicks in the last N days of feedback only (r3b 'prev_round'); 0 = off.
Settings: config.json {"settings": {...}} next to this file, or env SOLUTION_<KEY>."""
import os, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_T0 = time.time()
SETTINGS = {"K": 1, "BURNT_SKIP": 1, "PHASE_MIN": 0, "PRIOR_N": 50.0, "COLD_TOP": 500, "REPEAT_RECLICKED": 1, "COLD_RULE": "lift",
            "WARM_RULE": "", "warm_m": 0.1, "warm_d": 0.1, "warm_early_h": 0.0, "warm_early_m": 0.2, "warm_early_d": 0.1,
            "NU_WINDOW_DAYS": 0.0, "CONS_W": 0.0, "CONS_MODE": "add", "CONS_EPS": 0.05, "CONS_T0": 1736380800.0, "GAME_MD_SINCE": 0}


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
    wr = str(s.get("WARM_RULE") or "")
    # ---- cold ranking by smoothed click-lift (expected clicks from the global rate at each event index) ----
    base = fb.groupby(fb.idx.clip(upper=60)).clicked.mean()
    fb["e"] = base.reindex(fb.idx.clip(upper=60)).values
    g = fb.groupby("itemID").agg(c=("clicked", "sum"), e=("e", "sum"))
    p0 = 1.0
    g["lift"] = (g["c"] + s["PRIOR_N"] * fb.clicked.mean()) / (g["e"] + s["PRIOR_N"] * fb.clicked.mean())
    nwd = float(s.get("NU_WINDOW_DAYS") or 0.0)
    if nwd > 0 and len(fb):
        w = fb[(fb.clicked == 1) & (fb.timestamp >= fb.timestamp.max() - nwd * 86400.0)]
        g["cw"] = w.groupby("itemID").size().reindex(g.index).fillna(0).values
        g = g[g.index.isin(vf)].sort_values(["cw", "c"], ascending=False, kind="mergesort")
    else:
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
    last = last.sort_values(["user_id", "lt"], ascending=[True, False])
    last["vf"] = last.itemID.map(vf).values; last["vt"] = last.itemID.map(vt).values
    U = {} if wr in ("missdecay", "eb") else {u: (gg.itemID.values, gg.vf.values, gg.vt.values, gg.burnt.values.astype(bool), (gg.li.values >= s["PHASE_MIN"]), gg.nc.values)
         for u, gg in last.groupby("user_id", sort=False)}
    W = We = None
    if wr == "missdecay":
        We, W, n_e = _missdecay(fb, vf, vt, s, x)
    elif wr == "eb":   # Adarsh #160/#164: smoothed re-click rate after the first click, beta-binomial prior; ties -> most recent
        W = _eb(fb, cl, last, vf, vt); We = W; n_e = -1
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
        if W is not None:
            tup = (We if t < n_e else W).get(u)
            if tup is not None:
                its, a, bb = tup[0], tup[1], tup[2]
                v = (a <= t) & (t < bb)
                if v.any():
                    i0 = int(np.argmax(v)); pick = its[i0]
                    gms = int(s.get("GAME_MD_SINCE", 0))
                    if gms > 0 and len(tup) > 3 and tup[4][i0] >= gms:   # burnt consensus pick: a game-shown item with higher md wins
                        g = v & tup[5] & (tup[3] > tup[3][i0])
                        if g.any():
                            gi = np.flatnonzero(g); pick = its[gi[np.lexsort((-tup[6][gi], -tup[3][gi]))[0]]]
        elif u in U:
            its, a, bb, burnt, ph, nc = U[u]
            v = (a <= t) & (t < bb)
            if v.any():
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
            sh = shown.get(u) if int(s.get("COLD_SKIP_SHOWN", 1)) else None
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


def _eb(fb, cl, last, vf, vt):
    from math import lgamma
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
    L = last.merge(nk, on=["user_id", "itemID"], how="left")
    L["n"] = L["n"].fillna(0); L["k"] = L["k"].fillna(0)
    L["p"] = (L["k"] + kap * mu) / (L["n"] + kap)
    L = L.sort_values(["user_id", "p", "lt"], ascending=[True, False, False])
    print("[eb] mu %.4f kappa %d user-items with re-shows %d" % (mu, kap, len(nk)), flush=True)
    if "vf" not in L.columns:
        L["vf"] = L.itemID.map(vf).values; L["vt"] = L.itemID.map(vt).values
    return {u: (gg.itemID.values, gg.vf.values, gg.vt.values) for u, gg in L.groupby("user_id", sort=False)}


def _missdecay(fb, vf, vt, s, x):
    """Per user: the clicked catalogue items ordered by the missdecay score (late and early params), ties -> most recent
    click. Event order = timestamp, then file order (as the r3b code, which sorts the jsonl events stably by time)."""
    uc, uu = pd.factorize(fb.user_id)
    ic, ii = pd.factorize(fb.itemID)
    ec = pd.factorize(fb.event_id)[0]
    ts = fb.timestamp.values
    e_first = np.full(ec.max() + 1 if len(ec) else 0, len(ec), dtype=np.int64)
    np.minimum.at(e_first, ec, np.arange(len(ec)))
    e_t = np.zeros(len(e_first), dtype=ts.dtype); e_t[ec] = ts
    seq_e = np.empty(len(e_first), dtype=np.int64); seq_e[np.lexsort((e_first, e_t))] = np.arange(len(e_first))
    seq = seq_e[ec]
    key = uc.astype(np.int64) * (len(ii) + 1) + ic
    clk = fb.clicked.values == 1
    ck = pd.DataFrame({"k": key[clk], "q": seq[clk]}).groupby("k").q.agg(["max", "size"])
    keys = ck.index.values; lseq = ck["max"].values; c = ck["size"].values.astype(np.float64)
    pos = np.searchsorted(keys, key); pos[pos >= len(keys)] = 0
    hit = keys[pos] == key
    shows = np.bincount(pos[hit], minlength=len(keys)).astype(np.float64)
    aft = hit & (seq > lseq[pos])
    since = np.bincount(pos[aft], minlength=len(keys)).astype(np.float64)
    cw = float(s.get("CONS_W") or 0.0)
    gf = np.zeros(len(keys))
    if cw > 0 and len(keys):
        gm = ts >= float(s.get("CONS_T0", 1736380800.0))
        gsh = np.bincount(pos[hit & gm], minlength=len(keys)).astype(np.float64)
        ne = pd.Series(ec[gm]).groupby(uc[gm]).nunique()
        nu = np.zeros(len(uu)); nu[ne.index.values] = ne.values
        nk = nu[keys // (len(ii) + 1)]
        gf = np.where(nk > 0, gsh / np.maximum(nk, 1), 0.0)
    P = pd.DataFrame({"user_id": uu.values[keys // (len(ii) + 1)], "itemID": ii.values[keys % (len(ii) + 1)],
                      "lseq": lseq})
    ok = P.itemID.isin(vf).values
    P = P[ok]; c = c[ok]; shows = shows[ok]; since = since[ok]; gf = gf[ok]
    P["vf"] = P.itemID.map(vf).values; P["vt"] = P.itemID.map(vt).values

    def build(m, d):
        num = c - m * (shows - c)
        sc = np.where(num > 0, num / (1.0 + d * since), num)
        if cw > 0 and str(s.get("CONS_MODE")) == "tie":
            Q = P.assign(sc=sc, gf=gf)
            mx = Q.groupby("user_id").sc.transform("max").values
            Q["b"] = np.where(sc >= mx - float(s.get("CONS_EPS", 0.05)), mx, sc)
            Q = Q.sort_values(["user_id", "b", "gf", "sc", "lseq"], ascending=[True, False, False, False, False])
        elif cw > 0:
            Q = P.assign(sc=sc + cw * gf, md0=sc, since=since, gs=gf > 0).sort_values(["user_id", "sc", "lseq"], ascending=[True, False, False])
        else:
            Q = P.assign(sc=sc).sort_values(["user_id", "sc", "lseq"], ascending=[True, False, False])
        uq = Q.user_id.values
        cut = np.flatnonzero(uq[1:] != uq[:-1]) + 1
        st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(uq)]])
        a_i, a_f, a_t = Q.itemID.values, Q.vf.values, Q.vt.values
        if "md0" in Q.columns:
            b_m, b_s, b_g, b_l = Q.md0.values, Q.since.values, Q.gs.values, Q.lseq.values.astype(np.float64)
            return {uq[i]: (a_i[i:j], a_f[i:j], a_t[i:j], b_m[i:j], b_s[i:j], b_g[i:j], b_l[i:j]) for i, j in zip(st.tolist(), en.tolist())}
        return {uq[i]: (a_i[i:j], a_f[i:j], a_t[i:j]) for i, j in zip(st.tolist(), en.tolist())}
    m, d = float(s["warm_m"]), float(s["warm_d"])
    late = build(m, d)
    eh = float(s.get("warm_early_h") or 0.0)
    em, ed = float(s["warm_early_m"]), float(s["warm_early_d"])
    if eh > 0 and len(x) and (em, ed) != (m, d):
        return build(em, ed), late, float(x.timestamp.min()) + eh * 3600.0
    return late, late, -np.inf


def _fallback(data_dir, have=None):
    """Watchdog answer: the most-clicked feedback item valid at the row time (any valid item if none)."""
    _, x, cat = _load(data_dir)
    try:
        p = os.path.join(data_dir, "feedback_long.parquet")
        fb = pd.read_parquet(p, columns=["itemID", "clicked"]) if os.path.exists(p) else             pd.read_csv(os.path.join(data_dir, "feedback_long.csv"), usecols=["itemID", "clicked"])
        rank = fb[fb.clicked == 1].itemID.value_counts().index
        rank = [i for i in rank[:300] if i in set(cat.itemID)]
    except Exception:
        rank = []
    vf = dict(zip(cat.itemID, cat.valid_from)); vt = dict(zip(cat.itemID, cat.valid_to))
    rf = np.array([vf[i] for i in rank]); rt = np.array([vt[i] for i in rank])
    cvf, cvt, cit = cat.valid_from.values, cat.valid_to.values, cat.itemID.values
    if have is not None:
        x = x[~x.rowid.isin(have)]
    out, cache = [], {}
    for t in x.timestamp.values:
        if t not in cache:
            ok = (rf <= t) & (t < rt) if len(rank) else np.zeros(0, bool)
            if ok.any():
                cache[t] = rank[int(np.argmax(ok))]
            else:
                ok2 = (cvf <= t) & (t < cvt)
                cache[t] = cit[int(np.argmax(ok2))] if ok2.any() else cit[0]
        out.append(cache[t])
    return pd.DataFrame({"rowid": x.rowid.astype(str).values, "itemID": out})


BOOSTER_BUDGET_S = 150.0   # wall-clock seconds from import the booster may use; rule picks stand for anything not returned


def _apply_booster(data_dir, res, s):
    """Optional residual booster: if booster.py sits next to this file and defines
    adjust(data_dir, picks_df, deadline_epoch) -> DataFrame(rowid, itemID) of OVERRIDES, apply the valid ones.
    Any crash, timeout, unknown rowid or item not valid at the row time -> that row keeps the rule's pick."""
    if not os.path.exists(os.path.join(HERE, "booster.py")) or int(s.get("BOOSTER_OFF", 0)):
        return res
    import threading, importlib.util
    out = {}
    deadline = _T0 + float(s.get("BOOSTER_BUDGET_S", BOOSTER_BUDGET_S))

    def run():
        try:
            spec = importlib.util.spec_from_file_location("booster", os.path.join(HERE, "booster.py"))
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            out["df"] = m.adjust(data_dir, res.copy(), deadline)
        except Exception as e:  # noqa: BLE001
            out["err"] = repr(e)
    th = threading.Thread(target=run, daemon=True); th.start()
    th.join(max(0.0, deadline - time.time()))
    if th.is_alive() or "df" not in out:
        print("!! booster ignored (%s)" % ("timeout" if th.is_alive() else out.get("err")), flush=True)
        return res
    try:
        ov = out["df"][["rowid", "itemID"]].astype(str).drop_duplicates("rowid")
        _, x, cat = _load(data_dir)
        x = x[["rowid", "timestamp"]].astype({"rowid": str})
        m = ov.merge(x, on="rowid").merge(cat[["itemID", "valid_from", "valid_to"]].astype({"itemID": str}), on="itemID")
        m = m[(m.valid_from <= m.timestamp) & (m.timestamp < m.valid_to)]
        r = res.set_index("rowid"); n0 = (r.loc[m.rowid, "itemID"].values != m.itemID.values).sum()
        r.loc[m.rowid, "itemID"] = m.itemID.values
        print("booster: %d overrides returned, %d valid applied, %d changed picks" % (len(ov), len(m), n0), flush=True)
        return r.reset_index()
    except Exception as e:  # noqa: BLE001
        print("!! booster output unusable (%r)" % (e,), flush=True)
        return res


def predict(data_dir, batch_size=256):
    s = _settings()
    try:
        res = _picks(data_dir, s)
    except Exception as e:  # watchdog: every row still gets a valid answer
        print("!! _picks failed (%r); fallback for all rows" % (e,), flush=True)
        res = _fallback(data_dir)
    try:  # any x_pred row missing from res also gets the fallback
        x = _load(data_dir)[1]
        miss = set(x.rowid.astype(str)) - set(res.rowid.astype(str))
        if miss:
            print("!! %d rows missing; fallback for them" % len(miss), flush=True)
            res = pd.concat([res, _fallback(data_dir, have=set(res.rowid.astype(str)))])
    except Exception:
        pass
    res = res.drop_duplicates("rowid")
    res = _apply_booster(data_dir, res, s)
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
