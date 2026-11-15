"""Round-3 replay: fit days 0-1, policy value on day-2 impression rows (clicks/matches), user-bootstrap SE.
usage: evalD.py [cfgjson]"""
import sys, time, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, r"C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/sasB")
import solution as S
H = "C:/Users/luka/Documents/Huawei/"
FAST = dict(MAXLEN=8, D=32, HEADS=1, BLOCKS=1, NEG_KEEP=0.15, EPOCHS=8, BS=4096, LR=3e-3, BUDGET=400)
VARS = {"sasB_rep": {}, "sasB_ctx_norep": dict(REP=False), "starter_like": dict(CTX=False, IHB=False, REP=False, COLD="pop")}
d = H + "phase-2-round-3-input/"
fl = pd.read_parquet(d + "feedback_long.parquet"); cat = pd.read_csv(d + "catalog.csv")
T2 = 1736121600 + 2 * 86400
tr = fl[fl.timestamp < T2].reset_index(drop=True); te = fl[fl.timestamp >= T2].reset_index(drop=True)
allit = pd.Index(sorted(set(fl.itemID) | set(cat.itemID)))
hcat = pd.DataFrame({"itemID": allit, "valid_from": 0, "valid_to": 1 << 40})
ev = te.groupby("event_id", sort=False).agg(u=("user_id", "first"), ts=("timestamp", "first"))
users = ev.u.to_numpy(); ts = ev.ts.to_numpy(np.int64)
print(f"day-2: {len(ev)} events, {len(te)} rows, row CTR {te.clicked.mean()*100:.2f}%", flush=True)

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



picks = {}
# anchor: most recent past click (train), else most-clicked train item
trc = tr[tr.clicked == 1]
last = trc.sort_values("timestamp").groupby("user_id").itemID.last()
popitem = trc.itemID.value_counts().index[0]
picks["anchor"] = ev.u.map(last).fillna(popitem).to_numpy()
# item x hour CTR argmax (global policy)
g = tr.assign(h=S.hour_of(tr.timestamp)); glob = g.clicked.mean()
ci = g.groupby("itemID").clicked.agg(["sum", "count"]); pi = (ci["sum"] + 20 * glob) / (ci["count"] + 20)
ih = g.groupby(["itemID", "h"]).clicked.agg(["sum", "count"]).reset_index()
ih["p"] = (ih["sum"] + 20 * ih.itemID.map(pi)) / (ih["count"] + 20)
best_h = ih.sort_values("p").groupby("h").itemID.last()
picks["ctr_item_hour"] = pd.Series(S.hour_of(ts)).map(best_h).fillna(pi.idxmax()).to_numpy()

for nm, v in VARS.items():
    cfg = dict(FAST, **v, **(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}))
    t0 = time.time(); model = S.fit(tr, hcat, cfg, log=False); tf = time.time() - t0
    top = S.topk_full(model, hcat, users, ts, 1)[:, 0]
    picks[nm] = allit.to_numpy()[top]
    print(f"{nm}: fit {tf:.0f}s, predict {time.time()-t0-tf:.0f}s for {len(ev)} events, repw {model.rep.weight.detach().numpy().round(2).tolist()}", flush=True)
    if nm == "sasB_rep":
        # hybrid: anchor for users with past clicks, model for zero-click users
        known = ev.u.isin(last.index).to_numpy()
        picks["anchor+sasB_cold"] = np.where(known, picks["anchor"], picks[nm])
        # model restricted to the user's past clicks (best past click by model) vs anchor
        cand = trc[["user_id", "itemID"]].drop_duplicates()
        x = pd.DataFrame({"e": np.arange(len(ev)), "user_id": users, "ts": ts}).merge(cand, on="user_id")
        x["sc"] = model_scores(model, x.user_id.to_numpy(), x.ts.to_numpy(np.int64), x.itemID.to_numpy())
        bp = x.sort_values(["e", "sc"]).groupby("e").itemID.last()
        picks["sasB_best_past_click"] = np.where(known, pd.Series(np.arange(len(ev))).map(bp).fillna("").to_numpy(), picks["anchor"])
pd.to_pickle(picks, r"C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/sasB/picks.pkl")

eidx = pd.Series(np.arange(len(ev)), index=ev.index); re = eidx.reindex(te.event_id).to_numpy()
y = te.clicked.to_numpy(); shown = te.itemID.to_numpy(); uu = te.user_id.to_numpy()
uc, ucode = np.unique(uu, return_inverse=True)
B = np.random.default_rng(0).integers(0, len(uc), (300, len(uc)))
W = np.stack([np.bincount(b, minlength=len(uc)) for b in B])     # bootstrap user weights
stats = {}
for nm, p in picks.items():
    m = (shown == p[re])
    cu = np.bincount(ucode[m], weights=y[m], minlength=len(uc)); mu = np.bincount(ucode[m], minlength=len(uc)).astype(float)
    stats[nm] = (cu, mu)
ca, ma = stats["anchor"]
for nm, (cu, mu) in stats.items():
    v = cu.sum() / mu.sum(); bv = (W @ cu) / (W @ mu); bd = bv - (W @ ca) / (W @ ma)
    print(f"{nm:18s} value {v*100:6.2f}% (SE {bv.std()*100:.2f})  matches {int(mu.sum())} clicks {int(cu.sum())}  "
          f"diff vs anchor {(v - ca.sum()/ma.sum())*100:+.2f} (SE {bd.std()*100:.2f})")
