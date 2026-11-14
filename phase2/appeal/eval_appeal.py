"""Lane A vs item appeal (smoothed CTR) vs blend on held-out round-1 slates. See PREREG.md.
usage: eval_appeal.py FULL_INPUT_DIR MARKET_DIR EXTRAS_DIR [seeds]"""
import sys, os, json, time, numpy as np, pandas as pd
R0 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R0, os.path.join(R0, "phase2", "offer"), os.path.join(R0, "phase2", "market", "agents"),
                os.path.join(R0, "venue", "agents"), os.path.join(R0, "venue")]
import polars as pl, venue_offer as vo
full, mk, ex = sys.argv[1:4]; seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2").split(",")]
ids = json.load(open(os.path.join(ex, "item_ids.json")))
k2d = {k: i for i, k in enumerate(ids)}
hist = pl.read_parquet(os.path.join(mk, "history.parquet")); nI = int(hist["item_id"].max()) + 1
nI = max(nI, len(ids))
users = sorted(set(hist["user_id"].to_list()))
fb = pd.read_json(os.path.join(full, "feedback.jsonl"), lines=True, convert_dates=False)
cut = 1736294400
ev = fb[(fb.timestamp >= cut) & fb.clicked_item.notna()].reset_index(drop=True)

tr = fb[fb.timestamp < cut]
# serving-style click histories: user key -> [(dense item, t, 1)] before 8 Jan, last 50 (solution hist_len)
H = {}
for u, c, t in zip(tr.user_id, tr.clicked_item, tr.timestamp):
    if c is not None and c == c and c in k2d: H.setdefault(u, []).append((k2d[c], int(t), 1))
hs = [H.get(u, [])[-50:] for u in ev.user_id]
K = 3
cand = np.full((len(ev), K), -1, np.int64)
for r, l in enumerate(ev.displayed_items):
    for j, x in enumerate(l[:K]): cand[r, j] = k2d.get(x, -1)
clk = np.array([k2d.get(c, -2) for c in ev.clicked_item])
# smoothed CTR from the fit window
imp = np.zeros(nI); ck = np.zeros(nI)
for l, c in zip(tr.displayed_items, tr.clicked_item):
    for x in l:
        if x in k2d: imp[k2d[x]] += 1
    if c is not None and c == c and c in k2d: ck[k2d[c]] += 1
m = ck.sum() / imp.sum(); ctr = (ck + 20 * m) / (imp + 20)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
LA = []
for sd in seeds:
    t = time.time(); mdl = vo.fit_model(hist, [], nI, seed=sd)
    p = np.asarray(mdl.score(hs, cand), float); LA.append(lg(p))
    print(f"seed {sd}: fit+score {time.time()-t:.0f}s, regime {getattr(mdl, 'fit_info', {}).get('regime', '?') if isinstance(getattr(mdl,'fit_info',None), dict) else '?'}", flush=True)
A = np.mean(LA, 0); Rr = lg(ctr[np.maximum(cand, 0)])
rng = np.random.default_rng(0); Rc = lg(rng.permutation(ctr)[np.maximum(cand, 0)])
S = {"A_laneA": A, "R_ctr": Rr, "B0.5": A + 0.5 * Rr, "B1.0": A + 1.0 * Rr, "B2.0": A + 2.0 * Rr, "C_B1.0": A + Rc}
if len(LA) > 1: S["A_seed0"] = LA[0]
ukeys = pd.Index(sorted(ev.user_id.unique())); uu = ukeys.get_indexer(ev.user_id); nU = len(ukeys)
def peruser(sc):
    w = np.zeros(nU); t = np.zeros(nU)
    for r in range(len(ev)):
        ci = np.flatnonzero(cand[r] == clk[r])
        if cand[r].min() < -1 or len(ci) == 0: continue
        ci = ci[0]; x = sc[r, ci]
        for j in range(K):
            if j != ci and cand[r, j] >= 0:
                t[uu[r]] += 1; w[uu[r]] += 1.0 if x > sc[r, j] else (0.5 if x == sc[r, j] else 0.0)
    return w, t
Rs = {k: peruser(np.where(cand >= 0, v, -np.inf)) for k, v in S.items()}
us = np.flatnonzero(Rs["A_laneA"][1] > 0)
W = rng.multinomial(len(us), np.ones(len(us)) / len(us), size=1000)
bt = {k: (W @ w[us]) / (W @ t[us]) for k, (w, t) in Rs.items()}
print(f"held-out clicked slates {len(ev)}, users {len(us)}")
for k, (w, t) in Rs.items(): print(f"  {k:8s} AUC {w[us].sum()/t[us].sum():.4f}")
def cmp(a, b):
    d = bt[a] - bt[b]; print(f"  {a} - {b}: {d.mean():+.4f} +- {d.std():.4f} (z {d.mean()/d.std():.1f})")
for a in ("R_ctr", "B0.5", "B1.0", "B2.0"): cmp(a, "A_laneA")
cmp("B1.0", "C_B1.0")
