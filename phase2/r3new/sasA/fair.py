# usage: fair.py ROUND [qpkl]
import sys, hashlib, numpy as np, pandas as pd
r = sys.argv[1]; H = "C:/Users/luka/Documents/Huawei/"; I = H + f"phase-2-round-{r}-input/"
x = pd.read_csv(I + "x_pred.csv", dtype={"rowid": str}); lab = pd.read_csv(H + f"phase-2-round-{r}-labels.csv")
lab = lab.merge(x, on=["user_id", "timestamp"]).drop_duplicates(["rowid", "itemID"])
fb = pd.read_csv(I + "feedback_long.csv"); pc = fb[fb.clicked == 1].groupby("user_id").itemID.apply(set).to_dict()
ck = lab[lab.clicked == 1].groupby("rowid").itemID.first(); sl = lab.groupby("rowid").itemID.apply(set)
X = x[x.rowid.isin(ck.index)].copy(); X["ci"] = X.rowid.map(ck); X["sl"] = X.rowid.map(sl)
X["half"] = X.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2)
X["past"] = X.user_id.map(lambda u: pc.get(u, set()))
pol = {"anchor": f"anchor_r{r}.csv", "sas": f"sas_r{r}.csv", "H1": f"r{r}_h1_anchorvalid_else_sas.csv", "H3": f"r{r}_h3_sas_top50_pastclick.csv"}
for k, f in pol.items(): X[k] = X.rowid.map(pd.read_csv(f, dtype={"rowid": str}).set_index("rowid").itemID)
# (1) composition of SASRec picks (all x_pred rows) and on-slate win rate by type (clicked rows)
A = x.copy(); A["sas"] = A.rowid.map(pd.read_csv(f"sas_r{r}.csv", dtype={"rowid": str}).set_index("rowid").itemID)
A["anc"] = A.rowid.map(pd.read_csv(f"anchor_r{r}.csv", dtype={"rowid": str}).set_index("rowid").itemID)
A["ispast"] = [i in pc.get(u, ()) for u, i in zip(A.user_id, A.sas)]; A["known"] = A.user_id.isin(pc)
print(f"R{r} (1) SASRec picks, all rows: =anchor {np.mean(A.sas==A.anc):.3f}; a past click {A.ispast.mean():.3f}; either {np.mean((A.sas==A.anc)|A.ispast):.3f}"
      f" | known users only: =anchor {np.mean((A.sas==A.anc)[A.known]):.3f}, past click {A.ispast[A.known].mean():.3f}")
X["sas_past"] = [i in p for i, p in zip(X.sas, X.past)]; X["sas_on"] = [i in s for i, s in zip(X.sas, X.sl)]; X["sas_win"] = X.sas == X.ci
for nm, m in (("past-click picks", X.sas_past), ("non-past picks", ~X.sas_past)):
    t = X[m]; print(f"   {nm:16s} clicked rows {len(t):6d} on-slate {t.sas_on.mean():.3f} win|on {t.sas_win[t.sas_on].mean():.3f} (n_on {t.sas_on.sum()})")
# fresh-item reference: on-slate items that are not the user's past clicks, P(chosen | clicked row)
L = lab[lab.rowid.isin(ck.index)].merge(X[["rowid", "past"]], on="rowid"); L["fresh"] = [i not in p for i, p in zip(L.itemID, L.past)]
fr = L[L.fresh].clicked.mean(); n_sl = L.groupby("rowid").size().mean()
print(f"   fresh on-slate items: P(chosen|clicked row) {fr:.3f} (slate size {n_sl:.2f}); past-click on-slate items {L[~L.fresh].clicked.mean():.3f}")
if len(sys.argv) > 2:
    c = pd.read_pickle(sys.argv[2]); Q = dict(zip(zip(c.rowid, c.itemID), c.q_x))
    N = len(X); out = {}
    for k in pol:
        on = np.array([i in s for i, s in zip(X[k], X.sl)]); win = (X[k] == X.ci).values.astype(float)
        q = np.array([Q.get((rr, i), np.nan) for rr, i in zip(X.rowid, X[k])])
        offq = ~on & ~np.isnan(q); ext = ~on & np.isnan(q)
        v0 = np.where(on, win, np.where(offq, q, 0.0)); vf = np.where(ext, fr, v0); vc = np.where(offq, np.clip(q + .046, 0, 1), vf)
        out[k] = (v0, vf, vc); print(f"R{r} (2) {k:6s} on {on.mean():.3f} off-q {offq.mean():.3f} extrap {ext.mean():.3f} | value ext=0 {v0.mean()*100:6.2f}  ext=fresh {vf.mean()*100:6.2f}  +q.046 {vc.mean()*100:6.2f}")
    u = X.user_id.values; h = X.half.values
    def diff(a, b):
        d = a - b; g = pd.Series(d).groupby(u).sum(); se = np.sqrt(len(g)) * g.std() / N * 100
        return f"{d.mean()*100:+6.2f} (SE {se:.2f}) halves {d[h==0].mean()*100:+.2f}/{d[h==1].mean()*100:+.2f}"
    for k in ("sas", "H1", "H3"):
        print(f"   {k} - anchor: ext=0 {diff(out[k][0], out['anchor'][0])} | ext=fresh {diff(out[k][1], out['anchor'][1])} | +q.046 {diff(out[k][2], out['anchor'][2])}")
