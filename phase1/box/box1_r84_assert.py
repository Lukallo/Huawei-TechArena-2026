#!/usr/bin/env python3
"""box1: leak asserts for the R84d d6 frames (box/work/r84/ready_d6, Marsellus 09:52 / mia 09:49). Per exported frame:
ROWS  : day frame (c): every event in [c, c + 1 d); first frame (c): every event = the user's first event in [c, C6); score frame: rows == box5_d6_rows
        (as a set, and every score event >= C6); training frames: every event < C6 and ZERO event overlap with box5_d6 events.
FEATS : i_impr / i_clk / u_impr / u_clk recomputed from train.npz with events STRICTLY BEFORE the frame cut c must equal the frame's columns
        (exact, after detecting an identity / log1p transform); contrast = the same counts at c + 1 d (must NOT match) -> proves the cutoff.
  python box/box1_r84d6_assert.py
"""
import glob, os, numpy as np, polars as pl
DAY = 86400; C6 = int(os.environ.get("SC", 1737849600)); D = os.environ.get("D", "box/work/r84/ready_d6")   # generalised: SC = score cut, D = frame dir
T = np.load("data/train.npz"); ets, r_ev, r_u, r_i, r_c, eu = T["e_ts"], T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_user"]
rid = np.load("box/work/combo13/box5_rg_train_rowid.npy", allow_pickle=True) if os.path.exists("box/work/combo13/box5_rg_train_rowid.npy") else \
    pl.scan_csv("/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"].to_numpy()
rmap = pl.DataFrame({"rowid": rid.astype(str), "r": np.arange(len(rid))})
d6 = np.load(os.environ.get("SCORE_ROWS", "box/work/combo13/box5_d6_rows.npy")).astype(np.int64); d6ev = np.unique(r_ev[d6])
C4POOL = np.unique(r_ev[np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]]); YREF = os.environ.get("SCORE_Y")
rt = ets[r_ev]
def counts(cut):
    pre = rt < cut
    return (np.bincount(r_i[pre], minlength=50000), np.bincount(r_i[pre], weights=r_c[pre].astype(float), minlength=50000),
            np.bincount(r_u[pre], minlength=int(r_u.max()) + 1), np.bincount(r_u[pre], weights=r_c[pre].astype(float), minlength=int(r_u.max()) + 1))
def match(col, ref):
    nan = np.isnan(col); col = np.where(nan, 0.0, col)          # unseen user / item -> null in the rg frame == count 0 (asserted below)
    if nan.any() and not np.all(ref[nan] == 0): return None
    for nm, f in (("id", lambda x: x), ("log1p", np.log1p)):
        if np.allclose(col, f(ref), atol=1e-3, rtol=1e-4): return nm + (f"+null{nan.mean():.3f}" if nan.any() else "")
    return None
ok = True
for f in sorted(glob.glob(f"{D}/*.parquet")):
    b = os.path.basename(f)[:-8]; p = b.split("_"); kind = p[0]
    df = pl.read_parquet(f, columns=["rowid", "i_impr", "i_clk", "u_impr", "u_clk"]).join(rmap, on="rowid", how="left")
    assert df["r"].null_count() == 0, f"{b}: unmapped rowids"
    r = df["r"].to_numpy(); ev = np.unique(r_ev[r]); te = ets[ev]
    if kind == "score":
        c = int(p[1]); ea = np.setdiff1d(ev, d6ev); eb = np.setdiff1d(d6ev, ev)
        tie = len(ea) == len(eb) and np.array_equal(np.sort(eu[ea]), np.sort(eu[eb])) and set(zip(eu[ea].tolist(), ets[ea].tolist())) == set(zip(eu[eb].tolist(), ets[eb].tolist()))
        if len(ea) == 0 and len(eb) > 0:   # restricted score frame: absent SCORE_ROWS events must each be a same-user same-ts tie (verified at export)
            tie = all(any((eu[x] == eu[e]) and (ets[x] == ets[e]) for x in np.where(eu == eu[e])[0] if x != e) for e in eb)
        rows_ok = bool(tie and (te >= C6).all()); print(f"    score vs SCORE_ROWS: {len(ea)} events differ, all same-user same-timestamp ties: {tie}; exact row-set equality: {set(r.tolist()) == set(d6.tolist())}; overlap with C4 pool events: {len(np.intersect1d(ev, C4POOL))}")
        if YREF:
            lab = pl.read_parquet(f, columns=["rowid", "clicked"]).join(rmap, on="rowid", how="left"); pos = {x: k for k, x in enumerate(d6.tolist())}
            yy = np.load(YREF).ravel(); ok_lab = all(yy[pos[x]] == c_ for x, c_ in zip(lab["r"].to_list(), lab["clicked"].to_list())); print(f"    score labels == SCORE_Y: {ok_lab}"); rows_ok = rows_ok and ok_lab
        ovl = 0
    else:
        c, tgt = int(p[1]), p[2]
        if tgt == "day": rows_ok = bool(((te >= c) & (te < c + DAY)).all())
        else:
            m = np.where((ets >= c) & (ets < C6))[0]; _, fi = np.unique(eu[m], return_index=True); ref = m[fi]; ea = np.setdiff1d(ev, ref); eb = np.setdiff1d(ref, ev)
            tie = len(ea) == len(eb) and set(zip(eu[ea].tolist(), ets[ea].tolist())) == set(zip(eu[eb].tolist(), ets[eb].tolist())); rows_ok = bool(tie)
            print(f"    first-event set: {len(ea)} events differ, all same-user same-timestamp ties: {tie}")
        rows_ok = rows_ok and bool((te < C6).all()); ovl = len(np.intersect1d(ev, d6ev)) + (len(np.intersect1d(ev, C4POOL)) if C6 < 1737676800 else 0)   # C4-pool events banned as targets only for origins BEFORE C4 (C3); at C6 they are legit targets < C6
    ii, ic, ui, uc = counts(c); jj, jc, vi, vc = counts(c + DAY)
    it, us = r_i[r], r_u[r]
    res = {n: (match(df[n].to_numpy().astype(float), a[k]), match(df[n].to_numpy().astype(float), bb[k]))
           for n, a, bb, k in (("i_impr", ii, jj, it), ("i_clk", ic, jc, it), ("u_impr", ui, vi, us), ("u_clk", uc, vc, us))}
    feat_ok = all(v[0] is not None and v[1] is None for v in res.values())
    good = rows_ok and ovl == 0 and feat_ok; ok &= good
    print(f"{'OK ' if good else 'BAD'} {b}: rows {len(r):,} events {len(ev):,} rows_ok {rows_ok} overlap_d6 {ovl} | feats (<c, <c+1d): " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in res.items()), flush=True)
print("ALL ASSERTS PASS" if ok else "ASSERT FAILURE", flush=True)
