"""P2: does lane A's GBDT learn from a weaker item-CTR feature than it is served? Fit-time item stats are as-of
(counts before each training event: thin), inference stats use the whole window. Variants of the TRAINING item stats
(inference unchanged, everything fit strictly before the cut):
  base : as built (as-of counts)
  oof  : other-user-fold counts over the whole fit window (the fold state's own clk/imp/iclk; no own-label leak)
  shuf : control = oof with item ids permuted (the stats belong to a random other item)
each x {early stop (as built), SF = all rows, fixed 100 trees (emulates #120 VENUE_SHORT_FIXED)}; 3-seed bag.
python p2_itemstats.py A|B|C"""
import sys, time
import numpy as np
import common6 as C
import offer as O
from toolkit import gbdt as G

sp = sys.argv[1] if len(sys.argv) > 1 else "A"
NSEED = 3
h = C.load()
t_cut, t_end = C.split(h, sp)
d = C.heldout(h, t_cut, t_end)
n_items = int(h["item_id"].max()) + 1
perm = np.random.default_rng(7).permutation(n_items)
MODE = {"stats": "base", "sf": False}

orig_its = O.OfferModel._item_stat_feats


def its_wrap(self, st, items, clk=None, imp=None, iclk=None, tot_clk=None, tot_imp=None, tot_iclk=None):
    if clk is None or MODE["stats"] == "base":
        return orig_its(self, st, items, clk, imp, iclk, tot_clk, tot_imp, tot_iclk)
    it = items if MODE["stats"] == "oof" else perm[items]
    return orig_its(self, st, it)


orig_fit = G.fit


def fit_wrap(Xtr, ytr, Xva=None, yva=None, **kw):
    if MODE["sf"] and Xva is not None:
        X = np.concatenate([Xtr, Xva]); y = np.concatenate([ytr, yva])
        p = dict(kw.get("params") or {}); p["n"] = 100
        kw = {**kw, "params": p}
        return orig_fit(X, y, None, None, **kw)
    return orig_fit(Xtr, ytr, Xva, yva, **kw)


O.OfferModel._item_stat_feats = its_wrap
G.fit = fit_wrap
t0 = time.time()
clk, imp, ctr = C.item_stats(h, t_cut)
z_ctr = C.pick(d["cand"], ctr)
res = {"CTR20": (C.top_hit(z_ctr, d["cpos"]), C.slate_auc(z_ctr, d["cpos"], d["cand"]))}
for stats in ("base", "oof", "shuf"):
    for sf in (False, True):
        MODE.update(stats=stats, sf=sf)
        m = C.fit_laneA(h, t_cut, n_seeds=NSEED)
        z = m.score(d["hs"], d["cand"])
        nm = stats + ("+SF" if sf else "")
        res[nm] = (C.top_hit(z, d["cpos"]), C.slate_auc(z, d["cpos"], d["cand"]))
        print(f"  fitted {nm} ({time.time() - t0:.0f}s) regime {m.fit_info['regime'][:12]}", flush=True)
names = list(res)
cols = [res[k][0] for k in names] + [res[k][1] for k in names]
pairs = [("oof", "base"), ("oof+SF", "base+SF"), ("oof+SF", "base"), ("base+SF", "base"), ("shuf", "base"),
         ("shuf+SF", "base+SF"), ("oof+SF", "CTR20"), ("base", "CTR20")]
cols += [res[a][0] - res[b][0] for a, b in pairs] + [res[a][1] - res[b][1] for a, b in pairs]
se = C.boot(d["users"], cols)
L = len(names)
print(f"\nsplit {sp}: cut {int(t_cut)} end {t_end}; held-out clicked slates {len(d['cand']):,}, users {len(np.unique(d['users'])):,}")
print(f"| scorer | slate_acc | within-slate AUC |\n|---|---|---|")
for j, k in enumerate(names):
    print(f"| {k} | {res[k][0].mean():.4f} ± {se[j]:.4f} | {np.nanmean(res[k][1]):.4f} ± {se[L + j]:.4f} |")
print("\n| paired diff | slate_acc | z | AUC | z |\n|---|---|---|---|---|")
P = len(pairs)
for j, (a, b) in enumerate(pairs):
    da = (res[a][0] - res[b][0]).mean(); s1 = se[2 * L + j]
    db = np.nanmean(res[a][1] - res[b][1]); s2 = se[2 * L + P + j]
    print(f"| {a} - {b} | {da:+.4f} ± {s1:.4f} | {da / s1:+.1f} | {db:+.4f} ± {s2:.4f} | {db / s2:+.1f} |")
print(f"done in {time.time() - t0:.0f}s")
