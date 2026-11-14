"""Round-2 settings from round-1 labels. See DECIDE_R2.md.
usage: decide_r2.py INPUT_DIR LABELS.csv predsA predsB [predsC predsD]   (preds: rowid,itemID CSV or {rowid: item} JSON)
#112: the alpha rule also needs (real diff - uniform-pick null diff) > 2 SE; #113: CSV preds, C/D optional."""
import sys, json, numpy as np, pandas as pd
inp, labp = sys.argv[1], sys.argv[2]; preds = dict(zip("ABCD", sys.argv[3:7]))
if not {"A", "B"} <= set(preds): sys.exit("need at least predsA (alpha 0, as submitted) and predsB (alpha 1)")
def load_preds(f):  # #113: dump_preds.py / run_k.py write rowid,itemID CSV; older runs wrote JSON
    if str(f).lower().endswith(".csv"):
        p = pd.read_csv(f, dtype=str); return dict(zip(p.rowid, p.itemID))
    return dict(json.load(open(f)))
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
L["clicked"] = L.groupby(["e", "i"]).clicked.transform("max")   # an item offered by several teams sits on the
L = L.drop_duplicates(["e", "i"]).copy()                            # merged slate once (clicked if any copy was)
on = sp.csr_matrix((np.ones(len(L)), (L.e, L.i)), shape=(nE, nI))
ck = sp.csr_matrix((L.clicked.values.astype(float), (L.e, L.i)), shape=(nE, nI))
# #112 null: uniform pick within each clicked slate -> expected clicks of i = sum over its clicked slates of 1/|slate|
sz = np.bincount(L.e, minlength=nE).astype(float)
nu = sp.csr_matrix((1.0 / sz[L.e.values], (L.e, L.i)), shape=(nE, nI))
def share(Wm, M=None):  # (B, nI)
    a = np.asarray((sp.csr_matrix(Wm) @ on).todense()); c = np.asarray((sp.csr_matrix(Wm) @ (ck if M is None else M)).todense())
    return np.where(a > 0, c / np.maximum(a, 1e-9), np.nan)
s_pt = share(np.ones((1, nE)))[0]; s_bt = share(W); n_bt = share(W, nu)
print(f"label events {len(ev)}, clicked {nE}, click rate {ev.clk.mean():.3f}, items on clicked slates {nI}, "
      f"median slate {lab.groupby('event_id').itemID.nunique().median()}")
V = {}
off = {}
for k, f in preds.items():
    p = load_preds(f); o = x.rowid.map(p); off[k] = o
    idx = items.get_indexer(o.fillna("")); cov = (idx >= 0) & ~np.isnan(s_pt[np.maximum(idx, 0)])
    V[k] = (idx, cov)
fillA = fillN = None
res, resN = {}, {}
for k in [c for c in "ABCD" if c in preds]:
    idx, cov = V[k]
    sb = np.where(cov[None, :], s_bt[:, np.maximum(idx, 0)], np.nan)
    nb = np.where(cov[None, :], n_bt[:, np.maximum(idx, 0)], np.nan)
    if fillA is None: fillA, fillN = np.nanmean(sb, 1), np.nanmean(nb, 1)
    res[k] = np.where(np.isnan(sb), fillA[:, None], sb).mean(1)
    resN[k] = np.where(np.isnan(nb), fillN[:, None], nb).mean(1)
    print(f"V({k}) {res[k].mean():.4f}  null V {resN[k].mean():.4f}  coverage {cov.mean():.3f}  distinct offers {off[k].nunique()}")
z_ = lambda v: v.mean() / max(v.std(), 1e-12)
for a, b in (("B", "A"), ("C", "A"), ("D", "B"), ("D", "A")):
    if a not in res or b not in res: continue
    d = res[a] - res[b]; dn = resN[a] - resN[b]; adj = d - dn
    print(f"V({a})-V({b}) {d.mean():+.4f} +- {d.std():.4f} (z {z_(d):.1f}); null {dn.mean():+.4f} +- {dn.std():.4f}; "
          f"real - null {adj.mean():+.4f} +- {adj.std():.4f} (z {z_(adj):.1f})")
d = res["B"] - res["A"]; adj = d - (resN["B"] - resN["A"])
go = bool(z_(d) > 2 and z_(adj) > 2 and V["B"][1].mean() >= 0.5)
print(f"ALPHA RULE (#112, pre-registered): ship alpha 1 iff V(B)-V(A) > 2 SE, (real - null) > 2 SE, coverage(B) >= 0.5 "
      f"-> {'GO alpha 1' if go else 'NO GO: keep alpha 0'}")
# repeat check: past-click items on clicked slates vs others, realised share
L["past"] = [i in past.get(u, ()) for u, i in zip(L.user_id, L.itemID)]
for nm, m in (("past click", L.past.values), ("other", ~L.past.values)):
    pass
a1 = np.bincount(L.e[L.past], minlength=nE).astype(float); c1 = np.bincount(L.e[L.past], L.clicked[L.past], minlength=nE)
a0 = np.bincount(L.e[~L.past], minlength=nE).astype(float); c0 = np.bincount(L.e[~L.past], L.clicked[~L.past], minlength=nE)
r1 = (W @ c1) / (W @ a1); r0 = (W @ c0) / (W @ a0); d = r1 - r0
print(f"R(past click) {c1.sum()/max(a1.sum(),1):.4f} (n {int(a1.sum())})  R(other) {c0.sum()/a0.sum():.4f} (n {int(a0.sum())})  "
      f"diff {d.mean():+.4f} +- {d.std():.4f} (z {d.mean()/d.std():.1f})")

# ---- new users and late-arrival items (COLD_R2.md) ----
cat = pd.read_csv(inp.rstrip("/") + "/catalog.csv", dtype={"itemID": str})
seenU = set(fb.user_id); L["newu"] = ~L.user_id.isin(seenU)
fl = fb.explode("displayed_items")
it = fl.groupby("displayed_items").size().rename("imp").to_frame().join(
    fb[fb.clicked_item.notna()].groupby("clicked_item").size().rename("clk")).fillna(0)
mm = it.clk.sum() / it.imp.sum(); it["s300"] = (it.clk + 300 * mm) / (it.imp + 300)
top20 = list(it.s300.sort_values(ascending=False).index[:20])
gave = x[~x.user_id.isin(seenU)].rowid.map(load_preds(preds["A"])).value_counts().index[0]
def grp_share(mask_rows, sel):
    m = mask_rows & L.itemID.isin(sel).values
    a = np.bincount(L.e[m], minlength=nE).astype(float); c = np.bincount(L.e[m], L.clicked[m], minlength=nE)
    return a, c
for lab_, um in (("new users", L.newu.values), ("all users", np.ones(len(L), bool))):
    a1, c1 = grp_share(um, top20); a0, c0 = grp_share(um, [gave])
    r1 = (W @ c1) / (W @ a1); r0 = (W @ c0) / (W @ a0); d = r1 - r0
    print(f"[{lab_}] top-20 a300 share {c1.sum()/max(a1.sum(),1):.4f} (n {int(a1.sum())}) vs our item {gave[-6:]} "
          f"{c0.sum()/max(a0.sum(),1):.4f} (n {int(a0.sum())}): diff {np.nanmean(d):+.4f} +- {np.nanstd(d):.4f}")
w0 = cat.valid_from.min(); late = set(cat.itemID[cat.valid_from > w0])
vf = cat.set_index("itemID").valid_from
L["late"] = L.itemID.isin(late)
a1 = np.bincount(L.e[L.late], minlength=nE).astype(float); c1 = np.bincount(L.e[L.late], L.clicked[L.late], minlength=nE)
a0 = np.bincount(L.e[~L.late], minlength=nE).astype(float); c0 = np.bincount(L.e[~L.late], L.clicked[~L.late], minlength=nE)
d = (W @ c1) / (W @ a1) - (W @ c0) / (W @ a0)
print(f"late-arrival items share {c1.sum()/max(a1.sum(),1):.4f} (n {int(a1.sum())}) vs others {c0.sum()/a0.sum():.4f}: "
      f"diff {np.nanmean(d):+.4f} +- {np.nanstd(d):.4f}")
Lt = L[L.late].copy()
if len(Lt):
    Lt["age_h"] = (Lt.timestamp - Lt.itemID.map(vf)) / 3600
    print(Lt.groupby(pd.cut(Lt.age_h, [-1, 6, 24, 48, 120])).clicked.agg(["mean", "size"]))

# ---- our most-offered items in round 1 (A) vs the top-20 a300 set: realised share given click, all users ----
pa = x.rowid.map(load_preds(preds["A"])).value_counts()
print("our top offered items in round 1 (rows, realised share given click, n on clicked slates):")
for k, v in pa.head(8).items():
    m_ = L.itemID.values == k
    print(f"  {k[-6:]} rows {v:6d} share {L.clicked[m_].mean() if m_.any() else float('nan'):.4f} n {int(m_.sum())}"
          f"  in top-20 a300: {k in top20}")
m_ = L.itemID.isin(top20).values; print(f"  top-20 a300 set: share {L.clicked[m_].mean():.4f} n {int(m_.sum())}")
print(f"  all items: share {L.clicked.mean():.4f} n {len(L)}")
