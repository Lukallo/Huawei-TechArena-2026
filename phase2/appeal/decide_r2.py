"""Round-2 settings from round-1 labels. See DECIDE_R2.md."""
import sys, json, numpy as np, pandas as pd
inp, labp = sys.argv[1], sys.argv[2]; preds = dict(zip("ABCD", sys.argv[3:7]))
lab = pd.read_csv(labp, dtype={"event_id": str, "user_id": str, "itemID": str})
x = pd.read_csv(inp.rstrip("/") + "/x_pred.csv", dtype=str); x["t"] = x.timestamp.astype(np.int64)
fb = pd.read_json(inp.rstrip("/") + "/feedback.jsonl", lines=True, convert_dates=False)
past = fb[fb.clicked_item.notna()].groupby("user_id").clicked_item.apply(set).to_dict()
ev = lab.groupby("event_id").agg(user=("user_id", "first"), ts=("timestamp", "first"), clk=("clicked", "max"))
ce = ev[ev.clk == 1].index
L = lab[lab.event_id.isin(ce)].copy()
eids = pd.Index(sorted(ce)); L["e"] = eids.get_indexer(L.event_id); nE = len(eids)
items = pd.Index(sorted(L.itemID.unique())); L["i"] = items.get_indexer(L.itemID); nI = len(items)
rng = np.random.default_rng(0); W = rng.multinomial(nE, np.ones(nE) / nE, size=1000).astype(float)
# per-event item appearance / click matrices are big; use bootstrap weights per event via sparse sums
import scipy.sparse as sp
on = sp.csr_matrix((np.ones(len(L)), (L.e, L.i)), shape=(nE, nI))
ck = sp.csr_matrix((L.clicked.values.astype(float), (L.e, L.i)), shape=(nE, nI))
def share(Wm):  # (B, nI)
    a = np.asarray((sp.csr_matrix(Wm) @ on).todense()); c = np.asarray((sp.csr_matrix(Wm) @ ck).todense())
    return np.where(a > 0, c / np.maximum(a, 1e-9), np.nan)
s_pt = share(np.ones((1, nE)))[0]; s_bt = share(W)
print(f"label events {len(ev)}, clicked {nE}, click rate {ev.clk.mean():.3f}, items on clicked slates {nI}, "
      f"median slate {lab.groupby('event_id').itemID.nunique().median()}")
V = {}
off = {}
for k, f in preds.items():
    p = dict(json.load(open(f))); o = x.rowid.map(p); off[k] = o
    idx = items.get_indexer(o.fillna("")); cov = (idx >= 0) & ~np.isnan(s_pt[np.maximum(idx, 0)])
    V[k] = (idx, cov)
fillA = None
res = {}
for k in "ABCD":
    idx, cov = V[k]
    sb = s_bt[:, np.maximum(idx, 0)]; sb = np.where(cov[None, :], sb, np.nan)
    if fillA is None: fillA = np.nanmean(sb, 1)
    sb = np.where(np.isnan(sb), fillA[:, None], sb); res[k] = sb.mean(1)
    print(f"V({k}) {res[k].mean():.4f}  coverage {cov.mean():.3f}  distinct offers {off[k].nunique()}")
for a, b in (("B", "A"), ("C", "A"), ("D", "B"), ("D", "A")):
    d = res[a] - res[b]; print(f"V({a})-V({b}) {d.mean():+.4f} +- {d.std():.4f} (z {d.mean()/max(d.std(),1e-12):.1f})")
# repeat check: past-click items on clicked slates vs others, realised share
L["past"] = [i in past.get(u, ()) for u, i in zip(L.user_id, L.itemID)]
for nm, m in (("past click", L.past.values), ("other", ~L.past.values)):
    pass
a1 = np.bincount(L.e[L.past], minlength=nE).astype(float); c1 = np.bincount(L.e[L.past], L.clicked[L.past], minlength=nE)
a0 = np.bincount(L.e[~L.past], minlength=nE).astype(float); c0 = np.bincount(L.e[~L.past], L.clicked[~L.past], minlength=nE)
r1 = (W @ c1) / (W @ a1); r0 = (W @ c0) / (W @ a0); d = r1 - r0
print(f"R(past click) {c1.sum()/max(a1.sum(),1):.4f} (n {int(a1.sum())})  R(other) {c0.sum()/a0.sum():.4f} (n {int(a0.sum())})  "
      f"diff {d.mean():+.4f} +- {d.std():.4f} (z {d.mean()/d.std():.1f})")
