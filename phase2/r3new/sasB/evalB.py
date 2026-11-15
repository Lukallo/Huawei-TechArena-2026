"""Evaluate configs. usage: evalB.py r3hold|r1 cfgname [cfgname ...]"""
import sys, time, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, r"C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/sasB")
import solution as S
OUT = r"C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/sasB/"
H = "C:/Users/luka/Documents/Huawei/"
CFGS = {
    "starter": dict(MAXLEN=10, D=32, HEADS=1, BLOCKS=1, EPOCHS=8, LR=2e-3, CTX=False, IHB=False, REP=False, COLD="pop", NEG_KEEP=0.15, BS=4096, PATIENCE=99),
    "ctx": dict(REP=False),
    "ctxrep": dict(),
    "rep": dict(CTX=False, IHB=False),
    "rep_small": dict(MAXLEN=10, D=32, HEADS=1, BLOCKS=1, CTX=False, IHB=False),
}


def ctr_scores(fl, it_idx_fn, nitems):
    pass


def slate_eval(name, slate_sc, ITM, LAB, hits1, hits10, extra=""):
    m = ITM >= 0
    sc = np.where(m, slate_sc, -1e30); clk = LAB.argmax(1)
    acc = (sc.argmax(1) == clk).mean()
    z = sc - sc.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    ll = -lp[np.arange(len(clk)), clk].mean()
    print(f"{name:10s} slate_acc {acc*100:.2f} (SE {np.sqrt(acc*(1-acc)/len(clk))*100:.2f}) slate_ll {ll:.4f} "
          f"hit@1 {hits1*100:.3f} hit@10 {hits10*100:.3f} {extra}", flush=True)


def main():
    mode, names = sys.argv[1], sys.argv[2:]
    if mode == "r3hold":
        d = H + "phase-2-round-3-input/"
        fl = pd.read_parquet(d + "feedback_long.parquet"); cat = pd.read_csv(d + "catalog.csv")
        T2 = 1736121600 + 2 * 86400
        tr = fl[fl.timestamp < T2].reset_index(drop=True); te = fl[fl.timestamp >= T2]
        ce = te.groupby("event_id").clicked.max(); ce = ce[ce > 0].index
        te = te[te.event_id.isin(ce)].copy()
        te["pos"] = te.groupby("event_id").cumcount()
        ev = te.groupby("event_id", sort=False).agg(u=("user_id", "first"), ts=("timestamp", "first"))
        evid = {e: i for i, e in enumerate(ev.index)}; te["e"] = te.event_id.map(evid)
        K = te.pos.max() + 1; E = len(ev)
        ITMs = np.full((E, K), None, object); ITMs[te.e, te.pos] = te.itemID.to_numpy()
        LAB = np.zeros((E, K)); LAB[te.e, te.pos] = te.clicked.to_numpy()
        ckitem = ITMs[np.arange(E), LAB.argmax(1)]
        # catalogue for the holdout: items available at some point on day 2 (catalog covers prediction window, so use
        # all items seen in feedback + catalog, always valid)
        allit = pd.Index(sorted(set(fl.itemID) | set(cat.itemID)))
        hcat = pd.DataFrame({"itemID": allit, "valid_from": 0, "valid_to": 1 << 40})
        users = ev.u.to_numpy(); ts = ev.ts.to_numpy(np.int64)
        print(f"train events {tr.event_id.nunique()}, test clicked events {E}, frac test users w/o train clicks "
              f"{(~pd.Series(users).isin(tr[tr.clicked==1].user_id)).mean():.3f}", flush=True)
        for nm in names:
            t0 = time.time()
            if nm == "ctr":
                g = tr.assign(h=S.hour_of(tr.timestamp))
                ci = g.groupby("itemID").clicked.agg(["sum", "count"]); glob = g.clicked.mean()
                pi = (ci["sum"] + 20 * glob) / (ci["count"] + 20)
                ih = g.groupby(["itemID", "h"]).clicked.agg(["sum", "count"]).reset_index()
                ih["p"] = (ih["sum"] + 20 * ih.itemID.map(pi)) / (ih["count"] + 20)
                P = np.tile(pi.reindex(allit).fillna(glob).to_numpy()[:, None], (1, 24))
                P[allit.get_indexer(ih.itemID), ih.h] = ih.p
                qh = S.hour_of(ts); iidx = np.vectorize(lambda x: -1 if x is None else allit.get_loc(x))(ITMs)
                sc = np.where(iidx >= 0, np.log(P[np.maximum(iidx, 0), qh[:, None]]), -1e30)
                full = P[:, qh].T; top = np.argsort(-full, 1)[:, :10]
                cki = allit.get_indexer(ckitem)
                h1 = (top[:, 0] == cki).mean(); h10 = (top == cki[:, None]).any(1).mean()
                slate_eval("ctr", sc, iidx, LAB, h1, h10, f"[{time.time()-t0:.0f}s]")
                continue
            model = S.fit(tr, hcat, CFGS[nm]); tfit = time.time() - t0
            data = model.data
            iidx = np.vectorize(lambda x: -1 if x is None else data.items.get_loc(x))(ITMs)
            with torch.no_grad():
                SEQ, CH, LN, QH = (torch.as_tensor(x) for x in data.seqs(users, ts))
                r = model.h(SEQ, CH, LN, QH)
                it = torch.as_tensor(np.maximum(iidx, 0) + 1)
                # re-offer counts from train totals
                uc = data.users.get_indexer(users).astype(np.int64)
                key = np.where(uc[:, None] >= 0, uc[:, None] * (1 << 20) + it.numpy(), -1)
                p = np.searchsorted(data.pkey, key); p = np.minimum(p, len(data.pkey) - 1); f = data.pkey[p] == key
                rp = torch.as_tensor(np.stack([np.where(f, data.pc[p], 0), np.where(f, data.ps[p], 0)], -1), dtype=torch.float32)
                sc = model.score(r, it, QH, rp).numpy()
                if model.c["COLD"] == "pop":
                    cold = (LN == 1).numpy(); sc[cold] = data.pop[it.numpy()][cold]
            top = S.topk_full(model, hcat, users, ts, 10)
            cki = hcat.itemID.reindex(range(len(hcat))).to_numpy()
            topit = hcat.itemID.to_numpy()[top]
            h1 = (topit[:, 0] == ckitem).mean(); h10 = (topit == ckitem[:, None]).any(1).mean()
            w = model.rep.weight.detach().numpy().round(2).tolist()
            slate_eval(nm, sc, iidx, LAB, h1, h10, f"[fit {tfit:.0f}s total {time.time()-t0:.0f}s] repw {w}")
    else:
        d = H + "phase-2-round-1-input/"
        lab = pd.read_csv(H + "phase-2-round-1-labels.csv")
        xp = pd.read_csv(d + "x_pred.csv", dtype={"rowid": str})
        evs = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"))
        slate = lab.groupby("event_id").itemID.apply(set)
        evs = evs.reset_index().merge(xp, on=["user_id", "timestamp"])
        clicked = lab[lab.clicked == 1].groupby("event_id").itemID.first()
        files = []
        for nm in names:
            t0 = time.time(); fn = OUT + f"r1_{nm}.csv"
            if nm == "ctr":
                fl = pd.read_parquet(d + "feedback_long.parquet"); cat = pd.read_csv(d + "catalog.csv")
                g = fl.assign(h=S.hour_of(fl.timestamp)); glob = g.clicked.mean()
                ci = g.groupby("itemID").clicked.agg(["sum", "count"]); pi = (ci["sum"] + 20 * glob) / (ci["count"] + 20)
                ih = g.groupby(["itemID", "h"]).clicked.agg(["sum", "count"]).reset_index()
                ih["p"] = (ih["sum"] + 20 * ih.itemID.map(pi)) / (ih["count"] + 20)
                ix = pd.Index(cat.itemID); P = np.tile(pi.reindex(ix).fillna(glob).to_numpy()[:, None], (1, 24))
                k = ix.get_indexer(ih.itemID); ok = k >= 0; P[k[ok], ih.h[ok]] = ih.p[ok]
                tsx = xp.timestamp.to_numpy(np.int64); qh = S.hour_of(tsx)
                av = (cat.valid_from.to_numpy()[None] <= tsx[:, None]) & (tsx[:, None] < cat.valid_to.to_numpy()[None])
                sc = np.where(av, P[:, qh].T, -1); pred = cat.itemID.to_numpy()[sc.argmax(1)]
                pd.DataFrame({"rowid": xp.rowid, "itemID": pred}).to_csv(fn, index=False)
            else:
                S.CFG.update(CFGS[nm]) if False else None
                old = dict(S.CFG); S.CFG.update(CFGS[nm])
                rows = [r for b in S.predict(d, 1000) for r in b]; S.CFG.clear(); S.CFG.update(old)
                pd.DataFrame(rows, columns=["rowid", "itemID"]).to_csv(fn, index=False)
            p = pd.read_csv(fn, dtype=str).set_index("rowid").itemID
            m = evs[evs.event_id.isin(clicked.index)].copy()
            m["ours"] = m.rowid.map(p); m["ck"] = m.event_id.map(clicked); m["sl"] = m.event_id.map(slate)
            on = np.array([o in s for o, s in zip(m.ours, m.sl)]); hit = (m.ours == m.ck).to_numpy()
            print(f"{nm:10s} r1 hit {hit.mean()*100:.2f}  on-slate {on.mean()*100:.2f}  win|on {hit[on].mean()*100 if on.any() else 0:.2f}  [{time.time()-t0:.0f}s]", flush=True)
            files.append(fn)
        print(" ".join(files))


main()
