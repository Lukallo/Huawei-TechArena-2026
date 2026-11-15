"""Narrow question: does the model pick a better PAST CLICK than recency? usage: evalC.py r3|r1 [cfgjson]"""
import sys, time, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, r"C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/sasB")
import solution as S
H = "C:/Users/luka/Documents/Huawei/"
FAST = dict(MAXLEN=8, D=32, HEADS=1, BLOCKS=1, NEG_KEEP=0.15, EPOCHS=5, BS=4096, LR=3e-3, BUDGET=400)
cfg = dict(FAST, **(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}))


def model_scores(model, users, ts, items):
    """score of (user, ts, item) rows incl. re-offer features from training totals."""
    data = model.data; out = np.zeros(len(users))
    for s in range(0, len(users), 8192):
        u, t, it = users[s:s+8192], ts[s:s+8192], items[s:s+8192]
        with torch.no_grad():
            SEQ, CH, LN, QH = (torch.as_tensor(x) for x in data.seqs(u, t))
            r = model.h(SEQ, CH, LN, QH)
            ii = data.items.get_indexer(it) + 1
            uc = data.users.get_indexer(u).astype(np.int64)
            key = np.where(uc >= 0, uc * (1 << 20) + ii, -1)
            p = np.minimum(np.searchsorted(data.pkey, key), len(data.pkey) - 1); f = data.pkey[p] == key
            rp = torch.as_tensor(np.stack([np.where(f, data.pc[p], 0), np.where(f, data.ps[p], 0)], -1)[:, None, :], dtype=torch.float32)
            out[s:s+8192] = model.score(r, torch.as_tensor(ii[:, None]), QH, rp)[:, 0].numpy()
    return out


def pair_auc(df, col):
    """within (user) pairs clicked vs not-clicked; returns (auc, npairs)."""
    num = den = 0.0
    for _, g in df.groupby("user_id"):
        y = g.clicked.to_numpy(); v = g[col].to_numpy()
        if y.min() == y.max(): continue
        a, b = v[y == 1], v[y == 0]
        num += ((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()); den += len(a) * len(b)
    return num / max(den, 1), int(den)


if sys.argv[1] == "r3":
    d = H + "phase-2-round-3-input/"
    fl = pd.read_parquet(d + "feedback_long.parquet"); cat = pd.read_csv(d + "catalog.csv")
    T2 = 1736121600 + 2 * 86400
    tr = fl[fl.timestamp < T2].reset_index(drop=True); te = fl[fl.timestamp >= T2]
    allit = pd.Index(sorted(set(fl.itemID) | set(cat.itemID)))
    hcat = pd.DataFrame({"itemID": allit, "valid_from": 0, "valid_to": 1 << 40})
    t0 = time.time(); model = S.fit(tr, hcat, cfg); print(f"fit {time.time()-t0:.0f}s repw {model.rep.weight.detach().numpy().round(3).tolist()}")
    ck = tr[tr.clicked == 1].groupby(["user_id", "itemID"]).timestamp.agg(["max", "count"]).reset_index()
    ck.columns = ["user_id", "itemID", "last", "nclk"]
    sh = tr.groupby(["user_id", "itemID"]).size().rename("nshow").reset_index()
    x = te.merge(ck, on=["user_id", "itemID"])            # day-2 re-shows of past clicks
    x = x.merge(sh, on=["user_id", "itemID"], how="left")
    print(f"day-2 rows re-showing a past click: {len(x)}, CTR {x.clicked.mean()*100:.2f}%  (users {x.user_id.nunique()})")
    x["model"] = model_scores(model, x.user_id.to_numpy(), x.timestamp.to_numpy(np.int64), x.itemID.to_numpy())
    x["rec"] = x["last"]; x["cnt"] = x.nclk + x["last"] * 1e-10
    for col in ["rec", "cnt", "model"]:
        from itertools import product
        y = x.clicked.to_numpy(); v = x[col].to_numpy(); a_, b_ = v[y == 1], v[y == 0]
        g = ((a_[:, None] > b_[None]).mean() + 0.5 * (a_[:, None] == b_[None]).mean())
        print(f"  pooled AUC (all re-shown past-click rows, {int(y.sum())} clicks): {col:6s} {g:.4f}")
        a, n = pair_auc(x, col); print(f"  within-user AUC clicked-vs-not among re-shown past clicks: {col:6s} {a:.4f}  pairs {n}")
    # also among ALL day-2 rows (fresh items included) of users w/ past clicks: model vs 'is past click'
else:
    d = H + "phase-2-round-1-input/"
    fl = pd.read_parquet(d + "feedback_long.parquet"); cat = pd.read_csv(d + "catalog.csv")
    xp = pd.read_csv(d + "x_pred.csv", dtype={"rowid": str})
    t0 = time.time(); model = S.fit(fl, cat, cfg); print(f"fit {time.time()-t0:.0f}s repw {model.rep.weight.detach().numpy().round(3).tolist()}")
    ck = fl[fl.clicked == 1].groupby(["user_id", "itemID"]).timestamp.agg(["max", "count"]).reset_index()
    ck.columns = ["user_id", "itemID", "last", "nclk"]
    c = xp.merge(ck, on="user_id").merge(cat, on="itemID")
    c = c[(c.valid_from <= c.timestamp) & (c.timestamp < c.valid_to)].copy()
    c["model"] = model_scores(model, c.user_id.to_numpy(), c.timestamp.to_numpy(np.int64), c.itemID.to_numpy())
    nval = c.groupby("rowid").size(); c = c[c.rowid.isin(nval[nval >= 2].index)]
    anc = c.sort_values(["rowid", "last"]).groupby("rowid").tail(1).set_index("rowid").itemID
    cnt = c.sort_values(["rowid", "nclk", "last"]).groupby("rowid").tail(1).set_index("rowid").itemID
    if len(sys.argv) > 3 and sys.argv[3] == "cnt": c["model"] = c.nclk * 1e10 + c["last"]
    if len(sys.argv) > 3 and sys.argv[3] == "blend": c["model"] = c.model + 1.0 * (c.groupby("rowid")["last"].rank(ascending=False) == 1)
    mod = c.sort_values(["rowid", "model"]).groupby("rowid").tail(1).set_index("rowid").itemID
    lab = pd.read_csv(H + "phase-2-round-1-labels.csv")
    ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first")).reset_index().merge(xp, on=["user_id", "timestamp"])
    slate = lab.groupby("event_id").itemID.apply(set); clk = lab[lab.clicked == 1].groupby("event_id").itemID.first()
    ev = ev[ev.rowid.isin(anc.index)].copy()
    ev["sl"] = ev.event_id.map(slate); ev["ck"] = ev.event_id.map(clk); ev["a"] = ev.rowid.map(anc); ev["m"] = ev.rowid.map(mod)
    print(f"x_pred rows with >=2 valid past clicks matched to labels: {len(ev)}, clicked {ev.ck.notna().sum()}, model!=anchor {(ev.a!=ev.m).mean()*100:.1f}%")
    ha = (ev.a == ev.ck).to_numpy(float); hm = (ev.m == ev.ck).to_numpy(float)
    oa = np.array([a in s for a, s in zip(ev.a, ev.sl)]); om = np.array([a in s for a, s in zip(ev.m, ev.sl)])
    dd = pd.DataFrame({"u": ev.user_id, "d": hm - ha}).groupby("u").d.sum().to_numpy()
    se = (dd[np.random.default_rng(0).integers(0, len(dd), (400, len(dd)))].sum(1) / len(ev) * 100).std()
    print(f"  per matched row: anchor hit {ha.mean()*100:.2f} on-slate {oa.mean()*100:.1f} win|on {ha[oa].mean()*100:.1f} | "
          f"model hit {hm.mean()*100:.2f} on-slate {om.mean()*100:.1f} win|on {hm[om].mean()*100:.1f} | diff {np.mean(hm-ha)*100:+.2f} (SE {se:.2f})")
    both = oa & om & (ev.a != ev.m).to_numpy()
    print(f"  rows where both picks on slate and differ: {both.sum()}, anchor wins {ha[both].sum():.0f}, model wins {hm[both].sum():.0f}")
