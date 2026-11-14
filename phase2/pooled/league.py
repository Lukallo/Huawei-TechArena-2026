"""Pooled-slate item league on round labels (see PREREG.md). usage: league.py ROUND1_INPUT LABELS.csv"""
import sys, json, numpy as np, pandas as pd
inp, labp = sys.argv[1].rstrip("/"), sys.argv[2]
lab = pd.read_csv(labp, dtype={"event_id": str, "user_id": str, "itemID": str})
fb = pd.read_json(inp + "/feedback.jsonl", lines=True, convert_dates=False)
cat = pd.read_csv(inp + "/catalog.csv", dtype={"itemID": str})
seen = set(fb.user_id)
ev = lab.groupby("event_id").agg(t=("timestamp", "first"), u=("user_id", "first"), c=("clicked", "max"))
lab = lab.drop_duplicates(["event_id", "itemID"])
L = lab[lab.event_id.isin(ev.index[ev.c == 1])].copy()
L["n"] = L.groupby("event_id").itemID.transform("size")
cut = pd.Timestamp("2025-01-12").timestamp()
L["sel"] = L.timestamp < cut; L["newu"] = ~L.user_id.isin(seen)
S, C = L[L.sel], L[~L.sel]
print(f"clicked label events: select {S.event_id.nunique()}, confirm {C.event_id.nunique()} "
      f"(new-user confirm {C[C.newu].event_id.nunique()}); slate size median {lab.groupby('event_id').size().median()}")
S = S.assign(inv=1.0 / S.n)
g = S.groupby("itemID").agg(sum=("clicked", "sum"), size=("inv", "sum")); s0 = g["sum"].sum() / g["size"].sum()
R = {f"L_k{k}": (g["sum"] + k * s0) / (g["size"] + k) for k in (20, 100)}     # adjusted league (#112)
fl = fb.explode("displayed_items"); imp = fl.groupby("displayed_items").size()
clk = fb[fb.clicked_item.notna()].groupby("clicked_item").size()
f = pd.DataFrame({"imp": imp}).join(clk.rename("clk")).fillna(0); m = f.clk.sum() / f.imp.sum()
R["F0_a300"] = (f.clk + 300 * m) / (f.imp + 300)
vf = cat.set_index("itemID")
okC = set(cat.itemID[(cat.valid_from <= C.timestamp.min()) & (cat.valid_to > C.timestamp.max())])
U = "itm_26ec3536f5917e5e62dce7312387e0d5"
ce = pd.Index(sorted(C.event_id.unique())); C = C.assign(e=ce.get_indexer(C.event_id)); nE = len(ce)
W = np.random.default_rng(0).multinomial(nE, np.ones(nE) / nE, size=1000).astype(float)
def share(items, mask):
    """ADJUSTED share (#112): clicks / sum of 1/|slate| (1.0 = random pick), so herding on consensus items doesn't count."""
    m_ = mask & C.itemID.isin(items).values
    a = np.bincount(C.e[m_], 1.0 / C.n[m_], minlength=nE); c = np.bincount(C.e[m_], C.clicked[m_], minlength=nE)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c.sum() / max(a.sum(), 1e-9), (W @ c) / (W @ a), int(m_.sum())
out = {}
for scope, mask in (("new users", C.newu.values), ("all users", np.ones(len(C), bool))):
    print(f"-- confirm, {scope}")
    for name, sc in R.items():
        top = [i for i in sc.sort_values(ascending=False).index if i in okC]
        for K in (1, 5, 20):
            p, b, n = share(top[:K], mask); out[(scope, name, K)] = b
            print(f"   {name:8s} K{K:<2d} share {p:.4f} (n {n})")
    p, b, n = share([U], mask); out[(scope, "U", 1)] = b; print(f"   U(87e0d5)   share {p:.4f} (n {n})")
    for name in ("L_k20", "L_k100"):
        d = out[(scope, name, 20)] - out[(scope, "F0_a300", 20)]; d2 = out[(scope, name, 20)] - out[(scope, "U", 1)]
        print(f"   {name} K20 - F0 K20: {np.nanmean(d):+.4f} +- {np.nanstd(d):.4f} | - U: {np.nanmean(d2):+.4f} +- {np.nanstd(d2):.4f}")
