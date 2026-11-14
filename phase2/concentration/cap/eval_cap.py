"""Issue #100 cap sweep, 3 splits, two-way bootstrap, item jackknife. See PREREG.md.
usage: python -I -B eval_cap.py FULL_INPUT_DIR WT_APPEAL CONC_DIR CAP_DIR"""
import json, os, sys, time
import numpy as np, pandas as pd

full, wt, conc, capd = sys.argv[1:5]
sys.path[:0] = [wt, os.path.join(wt, "phase2", "offer"), os.path.join(wt, "phase2", "market", "agents"),
                os.path.join(wt, "venue", "agents"), os.path.join(wt, "venue")]
import polars as pl, venue_offer as vo

D7, D8 = 1736208000, 1736294400
N_PRIOR, TAU_H, B, K_MODEL, K_POP, SEEDS = 20.0, 48.0, 1000, 50, 10, [0, 1, 2]
CAPS = [0.05, 0.10, 0.15, 0.20, 0.30]
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
fb = pd.read_json(os.path.join(full, "feedback.jsonl"), lines=True, convert_dates=False)
out = []
def P(s=""): print(s, flush=True); out.append(s)

def impressions(df, k2d):
    I, T, C, U = [], [], [], []
    for u, l, c, t in zip(df.user_id, df.displayed_items, df.clicked_item, df.timestamp):
        for x in dict.fromkeys(l):
            if x in k2d: I.append(k2d[x]); T.append(t); C.append(1.0 if x == c else 0.0); U.append(u)
    return np.array(I), np.array(T, float), np.array(C), np.array(U, object)

def allocate(Z, cand, cap, banned=None):
    """cap rule as spec'd; Z rows in timestamp order; cap None = argmax"""
    Z = Z.copy()
    if banned is not None: Z[np.isin(cand, banned)] = -np.inf
    if cap is None: return cand[np.arange(len(cand)), np.argmax(Z, 1)]
    cnt = {}; o = np.empty(len(cand), np.int64); order = np.argsort(-Z, 1, kind="stable")
    for r in range(len(cand)):
        pick = cand[r, order[r, 0]]
        for j in order[r]:
            if not np.isfinite(Z[r, j]): break
            if cnt.get(cand[r, j], 0) < cap: pick = cand[r, j]; break
        o[r] = pick; cnt[pick] = cnt.get(pick, 0) + 1
    return o

SPL = {}   # name -> dict(test df, offers {setting: item keys}, Z matrices for S3)
FITS = [("fit6", D7, os.path.join(conc, "mk"), os.path.join(conc, "ex"), [("S1", D7, D8), ("S3", D8, 10**12)]),
        ("fit67", D8, os.path.join(capd, "mk67"), os.path.join(capd, "ex67"), [("S2", D8, 10**12)])]
for fname, fit_end, mk, ex, tests in FITS:
    ids = json.load(open(os.path.join(ex, "item_ids.json"))); k2d = {k: i for i, k in enumerate(ids)}
    hist = pl.read_parquet(os.path.join(mk, "history.parquet"))
    assert int(hist["timestamp"].max()) < fit_end
    nI = max(int(hist["item_id"].max()) + 1, len(ids))
    tr = fb[fb.timestamp < fit_end]
    II, TT, CC, _ = impressions(tr, k2d)
    def item_rates(tau_h=None):
        w = np.ones(len(II)) if tau_h is None else np.exp(-(TT.max() - TT) / (tau_h * 3600.0))
        sw = np.bincount(II, weights=w, minlength=nI); sc = np.bincount(II, weights=w * CC, minlength=nI)
        g = sc.sum() / sw.sum(); return (sc + N_PRIOR * g) / (sw + N_PRIOR)
    PRI = {"plain": lg(item_rates()), "dctr": lg(item_rates(TAU_H))}
    clkf = np.bincount(II, weights=CC, minlength=nI)
    pop = np.argsort(-clkf, kind="stable")[:K_POP]
    H = {}
    for u, c, t in zip(tr.user_id, tr.clicked_item, tr.timestamp):
        if c is not None and c == c and c in k2d: H.setdefault(u, []).append((k2d[c], int(t), 1))
    models = []
    for sd in SEEDS:
        t0 = time.time(); models.append(vo.fit_model(hist, [], nI, seed=sd)); print(f"{fname} seed {sd} {time.time()-t0:.0f}s", flush=True)
    for sname, lo, hi in tests:
        te = fb[(fb.timestamp >= lo) & (fb.timestamp < hi)].sort_values("timestamp", kind="stable").reset_index(drop=True)
        hs = [H.get(u, [])[-50:] for u in te.user_id]
        c1 = np.vstack([np.asarray(models[0].candidates(hs[a:a + 4096], K_MODEL)) for a in range(0, len(hs), 4096)])
        cand = np.hstack([c1, np.tile(pop, (len(hs), 1))])
        LO = []
        for m in models:
            p = np.vstack([np.asarray(m.score(hs[a:a + 4096], cand[a:a + 4096]), float) for a in range(0, len(hs), 4096)])
            LO.append(np.where(np.isfinite(p), lg(p), np.nan))
        A = np.nanmean(LO, 0); A = np.where(np.isnan(A) | (cand < 0), -np.inf, A)
        Zs = {}
        for a_, pr in ((0.0, "dctr"), (1.0, "dctr"), (1.0, "plain"), (0.5, "dctr")):
            Zs[(a_, pr)] = np.where(np.isfinite(A), A + a_ * PRI[pr][np.maximum(cand, 0)], -np.inf)
        off = {"a0": allocate(Zs[(0.0, "dctr")], cand, None), "a1_dctr_unc": allocate(Zs[(1.0, "dctr")], cand, None)}
        N = len(te)
        for c in CAPS:
            cap = int(np.floor(c * N))
            off[f"a1_dctr_c{int(c*100)}"] = allocate(Zs[(1.0, "dctr")], cand, cap)
            off[f"a1_plain_c{int(c*100)}"] = allocate(Zs[(1.0, "plain")], cand, cap)
            off[f"a05_dctr_c{int(c*100)}"] = allocate(Zs[(0.5, "dctr")], cand, cap)
        ti, _, tc, tu = impressions(te, k2d)
        SPL[sname] = dict(te=te, ids=ids, cand=cand, Z1=Zs[(1.0, "dctr")], Z0=Zs[(0.0, "dctr")], N=N,
                          off={k: np.array([ids[j] for j in v], object) for k, v in off.items()},
                          imp=pd.DataFrame({"u": tu, "i": [ids[j] for j in ti], "c": tc}))
        print(f"{sname}: rows {N}, users {te.user_id.nunique()}, test CTR {tc.mean():.4f}", flush=True)

# ---- global bootstrap weights (Poisson(1), same across splits/settings)
gU = pd.Index(sorted(set().union(*[set(s["te"].user_id) | set(s["imp"].u) for s in SPL.values()])))
gI = pd.Index(sorted(set().union(*[set(np.concatenate(list(s["off"].values()))) for s in SPL.values()])))
rng = np.random.default_rng(100)
WU = rng.poisson(1.0, (B, len(gU))).astype(float); WI = rng.poisson(1.0, (B, len(gI))).astype(float)

def prep_eval(s):
    """per split: user x item test impressions/clicks over gI, bootstrap ctr"""
    imp = s["imp"]; imp = imp[imp.i.isin(gI)]
    uu = pd.Index(sorted(set(s["te"].user_id) | set(imp.u)))
    Imp = np.zeros((len(uu), len(gI))); Clk = np.zeros_like(Imp)
    r = uu.get_indexer(imp.u); k = gI.get_indexer(imp.i)
    np.add.at(Imp, (r, k), 1.0); np.add.at(Clk, (r, k), imp.c.values)
    Wu = WU[:, gU.get_indexer(uu)]
    bI, bC = Wu @ Imp, Wu @ Clk
    s.update(uu=uu, I0=Imp.sum(0), C0=Clk.sum(0), Wu=Wu, bctr=np.where(bI > 0, bC / np.where(bI > 0, bI, 1), 0), bok=bI > 0)
    s["ru"] = uu.get_indexer(s["te"].user_id)
    s["ctr"] = np.where(s["I0"] > 0, s["C0"] / np.maximum(s["I0"], 1), np.nan)
for s in SPL.values(): prep_eval(s)

def Vs(s, offer):
    O = np.zeros((len(s["uu"]), len(gI))); np.add.at(O, (s["ru"], gI.get_indexer(offer)), 1.0)
    o = O.sum(0); ok = s["I0"] > 0
    v = (o[ok] * s["ctr"][ok]).sum() / o[ok].sum(); cov = o[ok].sum() / len(offer)
    WO = s["Wu"] @ O
    num2 = (WO * WI * s["bctr"]).sum(1); den2 = (WO * WI * s["bok"]).sum(1)
    num1 = (WO * s["bctr"]).sum(1); den1 = (WO * s["bok"]).sum(1)
    return v, num2 / den2, num1 / den1, cov, o

R = {}
for sn, s in SPL.items():
    for k, offer in s["off"].items(): R[(sn, k)] = Vs(s, offer)
SN = ["S1", "S2", "S3"]
settings = ["a1_dctr_unc"] + [f"a1_dctr_c{int(c*100)}" for c in CAPS] + [f"a1_plain_c{int(c*100)}" for c in CAPS] + \
           [f"a05_dctr_c{int(c*100)}" for c in CAPS]
def d(sn, k):
    v, b2, b1, cov, o = R[(sn, k)]; v0, c2, c1, _, _ = R[(sn, "a0")]
    return v - v0, b2 - c2, b1 - c1
P("V(a0): " + ", ".join(f"{sn} {R[(sn,'a0')][0]:.4f} (cov {R[(sn,'a0')][3]:.3f})" for sn in SN) +
  "; test CTR " + ", ".join(f"{sn} {SPL[sn]['imp'].c.mean():.4f}" for sn in SN))
P(f"{'setting':14s} " + " ".join(f"{sn+' dV +- SE2 (SE1)':>26s}" for sn in SN) + f" {'pooled dV +- SE2':>18s} {'z2':>5s} {'P>0':>5s} {'-2SE':>7s} {'top1 S3':>7s} {'#it S3':>6s}")
POOL = {}
for k in settings:
    cells = []; pb2 = 0; pb1 = 0; pt = 0
    for sn in SN:
        dv, b2, b1 = d(sn, k); cells.append(f"{dv:+.4f}+-{np.nanstd(b2):.4f}({b1.std():.4f})")
        pt += dv / 3; pb2 = pb2 + b2 / 3; pb1 = pb1 + b1 / 3
    nanr = np.isnan(pb2).mean(); se = np.nanstd(pb2); POOL[k] = (pt, se, (pb2[~np.isnan(pb2)] > 0).mean(), [d(sn, k)[0] for sn in SN], pb1.std())
    o3 = pd.Series(SPL["S3"]["off"][k]).value_counts()
    P(f"{k:14s} " + " ".join(f"{c:>26s}" for c in cells) +
      f" {pt:+.4f}+-{se:.4f} {pt/se:+5.2f} {(pb2[~np.isnan(pb2)]>0).mean():5.3f} {pt-2*se:+.4f} {o3.iloc[0]/len(SPL['S3']['off'][k]):7.3f} {len(o3):6d}" + (f"  [{nanr:.1%} reps undefined: all offered items drawn 0]" if nanr else ""))

# ---- cap choice (pre-registered rule)
best = max(CAPS, key=lambda c: (round(np.mean(POOL[f"a1_dctr_c{int(c*100)}"][3]) / 0.001), c))
mx = max(np.mean(POOL[f"a1_dctr_c{int(c*100)}"][3]) for c in CAPS)
cstar = max(c for c in CAPS if np.mean(POOL[f"a1_dctr_c{int(c*100)}"][3]) >= mx - 0.001)
K = f"a1_dctr_c{int(cstar*100)}"; pt, se, pp, per, se1 = POOL[K]
P(f"\nchosen cap c* = {int(cstar*100)}% (best mean dV {mx:+.4f}, ties within 0.001 -> larger)")
P(f"c*: per split {['%+.4f' % x for x in per]}, pooled {pt:+.4f} +- {se:.4f} (two-way; user-only {se1:.4f}), z {pt/se:.2f}, "
  f"P(dV>0) {pp:.3f}, worst plausible (-2SE) {pt-2*se:+.4f}")
P("relative: pooled dV / mean V(a0) = " + f"{pt/np.mean([R[(sn,'a0')][0] for sn in SN]):+.1%}")

# ---- item jackknife + contribution on S3
s = SPL["S3"]
for k in sorted({K, "a1_dctr_c10"}):
    v, _, _, _, o = R[("S3", k)]; v0, _, _, _, o0 = R[("S3", "a0")]
    ok = s["I0"] > 0; ctr = np.where(ok, s["ctr"], 0)
    sh, sh0 = o * ok / (o * ok).sum(), o0 * ok / (o0 * ok).sum()
    contrib = (sh - sh0) * ctr          # dV = sum contrib exactly
    P(f"\nS3 {k}: dV {v-v0:+.4f} (= sum of item contributions {contrib.sum():+.4f}); top contributors:")
    P(f"  {'item':12s} {'share_s':>7s} {'share_a0':>8s} {'ctr8':>6s} {'imp8':>5s} {'contrib':>8s}")
    for j in np.argsort(-np.abs(contrib))[:8]:
        P(f"  {gI[j][-12:]:12s} {sh[j]:7.3f} {sh0[j]:8.3f} {ctr[j]:6.3f} {s['I0'][j]:5.0f} {contrib[j]:+8.4f}")
    used = np.flatnonzero(((o + o0) > 0) & ok); th = []
    for j in used:
        m = ok.copy(); m[j] = False
        th.append((o[m] * ctr[m]).sum() / o[m].sum() - (o0[m] * ctr[m]).sum() / o0[m].sum())
    th = np.array(th); n = len(th); jse = np.sqrt((n - 1) / n * ((th - th.mean()) ** 2).sum())
    P(f"  eval-drop jackknife over {n} offered items: SE {jse:.4f}; dV range [{th.min():+.4f}, {th.max():+.4f}] "
      f"(min when dropping {gI[used[th.argmin()]][-12:]}); any single drop <= 0: {bool((th <= 0).any())}")
    top = [gI[j] for j in np.argsort(-contrib)[:3]]
    k2d = {x: i for i, x in enumerate(s["ids"])}
    cap = int(np.floor(int(k.split("_c")[1]) / 100 * s["N"]))
    for nb in (1, 2, 3):
        ban = np.array([k2d[x] for x in top[:nb]])
        oo = np.array([s["ids"][j] for j in allocate(s["Z1"], s["cand"], cap, ban)], object)
        vv = Vs(s, oo)[0]
        o0b = np.array([s["ids"][j] for j in allocate(s["Z0"], s["cand"], None, ban)], object)
        vb0 = Vs(s, o0b)[0]
        P(f"  candidate-drop top {nb} contributors ({', '.join(x[-6:] for x in top[:nb])}) from both: V {vv:.4f} vs a0 {vb0:.4f}, dV {vv - vb0:+.4f}")
open(os.path.join(capd, "RESULT.txt"), "w").write("\n".join(out) + "\n")
