"""Concentration / winner's-curse check, fit 6 Jan -> test 8 Jan. See PREREG.md.
usage: python -I eval_conc.py FULL_INPUT_DIR MARKET_DIR EXTRAS_DIR WT_APPEAL [seeds]"""
import json, os, sys, time
import numpy as np, pandas as pd

full, mk, ex, wt = sys.argv[1:5]
seeds = [int(s) for s in (sys.argv[5] if len(sys.argv) > 5 else "0,1,2").split(",")]
sys.path[:0] = [wt, os.path.join(wt, "phase2", "offer"), os.path.join(wt, "phase2", "market", "agents"),
                os.path.join(wt, "venue", "agents"), os.path.join(wt, "venue")]
import polars as pl, venue_offer as vo

FIT_END, TEST0 = 1736208000, 1736294400   # fit: t < 7 Jan 00:00; test: 8 Jan
N_PRIOR, TAU_H, B, K_MODEL, K_POP = 20.0, 48.0, 1000, 50, 10
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

ids = json.load(open(os.path.join(ex, "item_ids.json"))); k2d = {k: i for i, k in enumerate(ids)}
hist = pl.read_parquet(os.path.join(mk, "history.parquet"))
nI = max(int(hist["item_id"].max()) + 1, len(ids))
fb = pd.read_json(os.path.join(full, "feedback.jsonl"), lines=True, convert_dates=False)
tr = fb[fb.timestamp < FIT_END]
te = fb[fb.timestamp >= TEST0].sort_values("timestamp", kind="stable").reset_index(drop=True)
assert int(hist["timestamp"].max()) < FIT_END

# ---- 6 Jan priors
II, TT, CC = [], [], []
for l, c, t in zip(tr.displayed_items, tr.clicked_item, tr.timestamp):
    for x in dict.fromkeys(l):
        if x in k2d: II.append(k2d[x]); TT.append(t); CC.append(1.0 if x == c else 0.0)
II, TT, CC = np.array(II), np.array(TT, float), np.array(CC)
def item_rates(tau_h=None):
    w = np.ones(len(II)) if tau_h is None else np.exp(-(TT.max() - TT) / (tau_h * 3600.0))
    sw = np.bincount(II, weights=w, minlength=nI); sc = np.bincount(II, weights=w * CC, minlength=nI)
    g = sc.sum() / sw.sum(); return (sc + N_PRIOR * g) / (sw + N_PRIOR)
imp6 = np.bincount(II, minlength=nI).astype(float); clk6 = np.bincount(II, weights=CC, minlength=nI)
base6 = clk6.sum() / imp6.sum()
PRI = {"plain": lg(item_rates()), "dctr": lg(item_rates(TAU_H))}
pop = np.argsort(-clk6, kind="stable")[:K_POP]          # 6 Jan most-clicked (solution popularity from events)

# ---- 8 Jan impressions/clicks per user x item (for ctr8 and the bootstrap)
ukeys = pd.Index(sorted(te.user_id.unique())); nU = len(ukeys)
iu, ii, ic = [], [], []
for u, l, c in zip(ukeys.get_indexer(te.user_id), te.displayed_items, te.clicked_item):
    for x in dict.fromkeys(l):
        j = k2d.get(x, -1)
        if j >= 0: iu.append(u); ii.append(j); ic.append(1.0 if x == c else 0.0)
iu, ii, ic = np.array(iu), np.array(ii), np.array(ic)
imp8 = np.bincount(ii, minlength=nI).astype(float); clk8 = np.bincount(ii, weights=ic, minlength=nI)
base8 = clk8.sum() / imp8.sum()

# ---- histories: 6 Jan clicks, last 50
H = {}
for u, c, t in zip(tr.user_id, tr.clicked_item, tr.timestamp):
    if c is not None and c == c and c in k2d: H.setdefault(u, []).append((k2d[c], int(t), 1))
hs = [H.get(u, [])[-50:] for u in te.user_id]
ru = ukeys.get_indexer(te.user_id)

# ---- lane A: offers over solution-style candidates, and the clicked-slate scores
ev = te[te.clicked_item.notna()].reset_index(drop=True)
hse = [H.get(u, [])[-50:] for u in ev.user_id]
K = 3; dc = np.full((len(ev), K), -1, np.int64)
for r, l in enumerate(ev.displayed_items):
    for j, x in enumerate(l[:K]): dc[r, j] = k2d.get(x, -1)
clk_e = np.array([k2d.get(c, -2) for c in ev.clicked_item])
LO, LE, cand = [], [], None
for sd in seeds:
    t0 = time.time(); m = vo.fit_model(hist, [], nI, seed=sd)
    if cand is None:
        c1 = np.vstack([np.asarray(m.candidates(hs[a:a + 4096], K_MODEL)) for a in range(0, len(hs), 4096)])
        cand = np.hstack([c1, np.tile(pop, (len(hs), 1))])
    p = np.vstack([np.asarray(m.score(hs[a:a + 4096], cand[a:a + 4096]), float) for a in range(0, len(hs), 4096)])
    LO.append(np.where(np.isfinite(p), lg(p), np.nan)); LE.append(lg(np.asarray(m.score(hse, dc), float)))
    print(f"seed {sd}: {time.time()-t0:.0f}s", flush=True)
A = np.nanmean(LO, 0); A = np.where(np.isnan(A) | (cand < 0), -np.inf, A)
# duplicates in cand (pop item also a model candidate): harmless for argmax / ranking order
AE = np.mean(LE, 0)
print(f"rows {len(te)}, users {nU}, cand width {cand.shape[1]}, base CTR 6 Jan {base6:.4f}, 8 Jan {base8:.4f}")

SET = [("a0", 0.0, "plain"), ("a0.5_plain", 0.5, "plain"), ("a1_plain", 1.0, "plain"),
       ("a0.5_dctr", 0.5, "dctr"), ("a1_dctr", 1.0, "dctr")]
def scores(alpha, pr, c, base): return base + alpha * pr[np.maximum(c, 0)]
OFF, AUCSC = {}, {}
for name, a, pr in SET:
    z = np.where(np.isfinite(A), scores(a, PRI[pr], cand, A), -np.inf)
    OFF[name] = cand[np.arange(len(cand)), np.argmax(z, 1)]
    AUCSC[name] = np.where(dc >= 0, scores(a, PRI[pr], dc, AE), -np.inf)
    if name == "a1_dctr": Z1 = z
for c in (0.05, 0.10):
    cap = int(np.floor(c * len(cand))); cnt = np.zeros(nI, np.int64); o = np.empty(len(cand), np.int64)
    order = np.argsort(-Z1, 1, kind="stable")
    for r in range(len(cand)):                     # rows already in timestamp order
        pick = cand[r, order[r, 0]]
        for j in order[r]:
            if not np.isfinite(Z1[r, j]): break
            if cnt[cand[r, j]] < cap: pick = cand[r, j]; break
        o[r] = pick; cnt[pick] += 1
    nm = f"a1_dctr_cap{int(c*100)}"; OFF[nm] = o; AUCSC[nm] = AUCSC["a1_dctr"]

# ---- bootstrap
rng = np.random.default_rng(0)
W = rng.multinomial(nU, np.ones(nU) / nU, size=B).astype(float)        # B x nU
used = np.unique(np.concatenate(list(OFF.values()))); col = {j: k for k, j in enumerate(used)}
nk = len(used); mI = np.isin(ii, used)
Imp = np.zeros((nU, nk)); Clk = np.zeros((nU, nk))
np.add.at(Imp, (iu[mI], [col[j] for j in ii[mI]]), 1.0); np.add.at(Clk, (iu[mI], [col[j] for j in ii[mI]]), ic[mI])
WI, WC = W @ Imp, W @ Clk
def Vstats(o):
    O = np.zeros((nU, nk)); np.add.at(O, (ru, [col[j] for j in o]), 1.0)
    I0, C0 = Imp.sum(0), Clk.sum(0); ok = I0 > 0
    v = (O.sum(0)[ok] * C0[ok] / I0[ok]).sum() / O.sum(0)[ok].sum()
    WO = W @ O; okb = WI > 0
    vb = (WO * np.where(okb, WC / np.where(okb, WI, 1), 0)).sum(1) / (WO * okb).sum(1)
    return v, vb, O.sum(0)[ok].sum() / len(o)
nUs = ukeys.get_indexer(ev.user_id)
def auc_user(sc):
    w = np.zeros(nU); t = np.zeros(nU)
    for r in range(len(ev)):
        ci = np.flatnonzero(dc[r] == clk_e[r])
        if len(ci) == 0: continue
        x = sc[r, ci[0]]
        for j in range(K):
            if j != ci[0] and dc[r, j] >= 0:
                t[nUs[r]] += 1; w[nUs[r]] += 1.0 if x > sc[r, j] else (0.5 if x == sc[r, j] else 0.0)
    return w, t
res = {}
for nm, o in OFF.items():
    v, vb, cov = Vstats(o); w, t = auc_user(AUCSC[nm]); ab = (W @ w) / (W @ t)
    cnts = pd.Series(o).value_counts(); sh = cnts.values / len(o)
    sup = imp8[o]
    res[nm] = dict(v=v, vb=vb, cov=cov, auc=w.sum() / t.sum(), ab=ab, nd=len(cnts), top1=sh[0], top10=sh[:10].sum(),
                   supmed=float(np.median(sup)), thin=float((sup < 20).mean()), cnts=cnts)
r0 = res["a0"]
out = []
P = lambda s: (print(s), out.append(s))
P(f"rows {len(te)} (8 Jan events), users {nU}; clicked slates {len(ev)}; seeds {seeds}; base CTR 6 Jan {base6:.4f} 8 Jan {base8:.4f}")
P(f"{'setting':16s} {'V=ctr8':>7s} {'dV vs a0':>17s} {'AUC':>6s} {'dAUC vs a0':>17s} {'cov':>5s} {'#items':>6s} {'top1':>5s} {'top10':>5s} {'imp8 med':>8s} {'thin<20':>7s}")
for nm, r in res.items():
    dv = r["vb"] - r0["vb"]; da = r["ab"] - r0["ab"]
    P(f"{nm:16s} {r['v']:7.4f} {r['v']-r0['v']:+.4f}+-{dv.std():.4f}(z{(r['v']-r0['v'])/max(dv.std(),1e-9):+4.1f}) "
      f"{r['auc']:6.4f} {r['auc']-r0['auc']:+.4f}+-{da.std():.4f}(z{(r['auc']-r0['auc'])/max(da.std(),1e-9):+4.1f}) "
      f"{r['cov']:5.3f} {r['nd']:6d} {r['top1']:5.3f} {r['top10']:5.3f} {r['supmed']:8.0f} {r['thin']:7.3f}")
for nm in ("a1_plain", "a1_dctr", "a0"):
    P(f"\nPERSISTENCE top 10 items by offer share, {nm} (lift = CTR / that day's global CTR; raw CTRs)")
    P(f"  {'item':12s} {'share':>6s} {'imp6':>5s} {'ctr6':>6s} {'lift6':>6s} {'imp8':>5s} {'ctr8':>6s} {'lift8':>6s}")
    cn = res[nm]["cnts"][:10]; l6 = []; l8 = []; ws = []
    for j, n in cn.items():
        c6 = clk6[j] / max(imp6[j], 1); c8 = clk8[j] / imp8[j] if imp8[j] else float("nan")
        P(f"  {ids[j][-12:]:12s} {n/len(te):6.3f} {imp6[j]:5.0f} {c6:6.3f} {c6/base6:6.2f} {imp8[j]:5.0f} {c8:6.3f} {c8/base8:6.2f}")
        ws.append(n); l6.append(np.log(max(c6, 1e-3) / base6)); l8.append(np.log(max(c8, 1e-3) / base8) if imp8[j] else np.nan)
    ws, l6, l8 = map(np.array, (ws, l6, l8)); ok = ~np.isnan(l8)
    tc6 = (ws * clk6[cn.index] / np.maximum(imp6[cn.index], 1)).sum() / ws.sum()
    tc8 = (ws[ok] * clk8[cn.index[ok]] / imp8[cn.index[ok]]).sum() / ws[ok].sum()
    P(f"  offer-weighted top-10: ctr6 {tc6:.3f} (lift {tc6/base6:.2f}) -> ctr8 {tc8:.3f} (lift {tc8/base8:.2f}); "
      f"retention log-lift8/log-lift6 = {np.log(tc8/base8)/np.log(tc6/base6):.2f}")
# selection-independent view: items ranked by 6 Jan smoothed CTR (top 10 / top 50 with >= 20 imps), 8 Jan lift
for pr in ("plain", "dctr"):
    q = np.argsort(-PRI[pr]); q = q[imp6[q] >= 1]
    for k in (10, 50):
        s = q[:k]; s8 = s[imp8[s] > 0]
        P(f"top-{k} by 6 Jan {pr} CTR: ctr6 {clk6[s].sum()/imp6[s].sum():.3f} (lift {clk6[s].sum()/imp6[s].sum()/base6:.2f}) -> "
          f"ctr8 {clk8[s8].sum()/imp8[s8].sum():.3f} (lift {clk8[s8].sum()/imp8[s8].sum()/base8:.2f}), imp6 {imp6[s].sum():.0f} imp8 {imp8[s8].sum():.0f}")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "RESULT.txt"), "w").write("\n".join(out) + "\n")
