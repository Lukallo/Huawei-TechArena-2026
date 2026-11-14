"""P4: with #120's fix emulated (SF: all rows, 100 trees), does anything beyond item stats help lane A's GBDT?
Columns are replaced by a constant at fit AND inference (feature removed). 3-seed bag. python p4_taste_ablation.py A|B"""
import sys, time
import numpy as np
import common6 as C
import offer as O
from toolkit import gbdt as G

sp = sys.argv[1] if len(sys.argv) > 1 else "A"
h = C.load(); t_cut, t_end = C.split(h, sp); d = C.heldout(h, t_cut, t_end)
DROP = {"cols": ()}
om = O.OfferModel._matrix
def mat(self, f):
    X = om(self, f)
    for nm in DROP["cols"]:
        X[:, self.features.index(nm)] = 0.0
    return X
O.OfferModel._matrix = mat
of = G.fit
def fw(Xtr, ytr, Xva=None, yva=None, **kw):
    if Xva is not None:
        p = dict(kw.get("params") or {}); p["n"] = 100
        return of(np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva]), None, None, **{**kw, "params": p})
    return of(Xtr, ytr, Xva, yva, **kw)
G.fit = fw
ITEM = ["item_clk_share", "item_imp_share", "item_ctr", "item_has_vec"]
TASTE = ["aff_mean", "aff_max", "aff_last", "aff_recent3", "aff_rank", "cooc_sum", "cooc_norm"]
USER = ["in_hist", "clicks_ago", "hist_len", "hist_uniq"]
clk, imp, ctr = C.item_stats(h, t_cut)
zc = C.pick(d["cand"], ctr)
res = {"CTR20": (C.top_hit(zc, d["cpos"]), C.slate_auc(zc, d["cpos"], d["cand"]))}
t0 = time.time()
for nm, drop in (("SF full", ()), ("SF no taste", TASTE), ("SF item only", TASTE + USER), ("SF no item stats", ITEM)):
    DROP["cols"] = tuple(drop)
    m = C.fit_laneA(h, t_cut, n_seeds=3)
    z = m.score(d["hs"], d["cand"])
    res[nm] = (C.top_hit(z, d["cpos"]), C.slate_auc(z, d["cpos"], d["cand"]))
names = list(res); base = res["SF full"]
cols = [res[k][0] for k in names] + [res[k][1] for k in names] + [res[k][0] - base[0] for k in names] + [res[k][1] - base[1] for k in names]
se = C.boot(d["users"], cols); L = len(names)
print(f"split {sp}: {len(d['cand']):,} held-out clicked slates ({time.time() - t0:.0f}s)")
print("| scorer | slate_acc | AUC | slate_acc - SF full | AUC - SF full |\n|---|---|---|---|---|")
for j, k in enumerate(names):
    print(f"| {k} | {res[k][0].mean():.4f} ± {se[j]:.4f} | {np.nanmean(res[k][1]):.4f} ± {se[L+j]:.4f} | "
          f"{(res[k][0]-base[0]).mean():+.4f} ± {se[2*L+j]:.4f} | {np.nanmean(res[k][1]-base[1]):+.4f} ± {se[3*L+j]:.4f} |")
