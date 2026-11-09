#!/usr/bin/env python3
# box4 note: copy of box/mia_reltaste.py @ loop-mia 49e8d26, run unchanged on box4 for mia (R-lane relative taste, 4 Nov 02:5x UTC; result: dead, 0 / 21 columns).
"""mia: within-slate RELATIVE taste lane (untested family) on B176. Label-free columns, everything < cut (C4 val / C7 eval).

Taste per row = cos(u_user, v_item) from several constructions, each built here or loaded:
  svd24, svd8 : BM25-weighted user x item click-key matrix SVD (vincent_ixfeat.py recipe, same seeds)
  ppmi16      : item PPMI SVD k16, user = Rocchio mean
  VF_<cut>    : optional extra item-vector files (R25 / joint-b14 / lw sphfit, rows = items), user = Rocchio mean;
                set VFS_VA="a.npy,b.npy" and VFS_EV="a_c7.npy,b_c7.npy" (same order, C4 / C7 fits)
Relative forms per construction (all within-event, event mean removed):
  sh{3,5,7}  softmax_j(beta * cos) over the slate's 10 items (beta in 3/5/7)
  gap        cos_j - max_{k!=j} cos_k (cos - slate max is == dmean once the event mean is removed); top  1[slate argmax];  rank  within-slate rank of cos (1..10);  dmean  cos - slate mean
Each form = within(average over constructions of within-standardised form)  [pt3s2-style averaging]; TASTES=vf0,vf1 limits the average
Evidence interactions: x_uev (z(log1p #events < cut)), x_r2 (z(debiased sharpness r2t = max(0,(n R^2 - 1)/(n - 1)) of the user's
clicked-key unit vectors, svd24 space; 0 for n < 2)). 21 columns. Each residualised on within(B176) (va beta, applied on ev too).
Skip rule: |corr| >= 0.85 with the within part of any existing offset (COMPS_VA list, default = box3_bundle's components).
Gate (vincent_gate form): base = probit-rank(B176_va); g per train half on GRID; select = splits {0,1}, confirm = {2,3};
confirm-half 1000-event bootstrap of the rep-1 stitched out-of-fold score vs base: WIN iff both confirm deltas > 0, P >= 0.85, p10 > 0.
Winners then stacked greedily (by confirm-boot P) and the stack re-gated; ev columns written for every WIN.

  BASE_VA=box/work/b176/box3_B176_va.npy BASE_EV=box/work/b176/box3_B176_ev.npy python box/mia_reltaste.py
Outputs: box/work/mia/mia_<col>_{va,ev}.npy (float32; va = pool va_rowidx order, ev = eval.npz row order) + mia_reltaste.tsv
Needs: data/train.npz, data/eval.npz, adx/pool_rg/pool_r6_rg.npz (same as vincent_ixfeat / box4_s2_poptaste).
"""
import hashlib
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC

NI, NU = 50000, 54456
C4, C7 = 1737676800, 1737936000
OUT = os.environ.get("OUT", "box/work/mia"); os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); EV = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
BETAS = (3.0, 5.0, 7.0)


def within(x, std=True):
    m = x.reshape(-1, 10).mean(1, keepdims=True); d = (x.reshape(-1, 10) - m).ravel()
    return d / (d.std() + 1e-12) if std else d


def z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


# ------------------------------------------------------------------ columns for one side
def build(side):
    if side == "va":
        cut = C4; R = Z["va_rowidx"]; D = T
        users, items, evs = T["r_user"][R].astype(np.int64), T["r_item"][R].astype(np.int64), T["r_ev"][R]
        vfs = [p for p in os.environ.get("VFS_VA", "").split(",") if p]
    else:
        cut = C7; D = EV
        users, items, evs = EV["r_user"].astype(np.int64), EV["r_item"].astype(np.int64), EV["r_ev"]
        vfs = [p for p in os.environ.get("VFS_EV", "").split(",") if p]
    assert D["e_ts"][evs].min() >= cut and len(users) % 10 == 0
    assert (evs.reshape(-1, 10) == evs.reshape(-1, 10)[:, :1]).all(), "rows must be 10-row event runs"
    r_ts = T["e_ts"][T["r_ev"]]; pre = r_ts < cut; ri = T["r_item"].astype(np.int64); clk = T["r_click"].astype(bool) & pre
    cu = [T["r_user"][clk].astype(np.int64)]; ci = [ri[clk]]
    for S in (T, EV):
        hu = np.repeat(S["e_user"].astype(np.int64), np.diff(S["h_off"])); mk = S["h_ts"] < cut
        cu.append(hu[mk]); ci.append(S["h_item"][mk].astype(np.int64))
    key = np.unique(np.concatenate(cu) * NI + np.concatenate(ci)); ku, kit = key // NI, key % NI
    nk = np.bincount(ku, minlength=NU).astype(float)
    unit = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)

    def rocchio(V):
        U = np.zeros((NU, V.shape[1])); np.add.at(U, ku, V[kit]); return U

    def bm25(k):
        df = np.bincount(kit, minlength=NI).astype(float); idf = np.log((NU - df + 0.5) / (df + 0.5) + 1)
        avg = nk[nk > 0].mean(); k1, b = 1.2, 0.75
        w = idf[kit] * (k1 + 1) / (1 + k1 * (1 - b + b * nk[ku] / avg))
        u, s, vt = svds(csr_matrix((w, (ku, kit)), shape=(NU, NI)), k=k, random_state=0)
        return unit(u * s), unit(vt.T.copy())

    def ppmi(k):
        X = csr_matrix((np.ones(len(key)), (ku, kit)), shape=(NU, NI)); C = (X.T @ X).tocoo(); m = C.row != C.col
        r, c, v = C.row[m], C.col[m], C.data[m].astype(float)
        rs = np.bincount(r, weights=v, minlength=NI); cs = np.bincount(c, weights=v, minlength=NI) ** 0.75
        pm = np.log(v * cs.sum() / (rs[r] * cs[c] + 1e-12) + 1e-12); kp = pm > 0
        u, s, vt = svds(csr_matrix((pm[kp], (r[kp], c[kp])), shape=(NI, NI)), k=k, random_state=0)
        E = unit(u * np.sqrt(s)); return unit(rocchio(E)), E

    tastes = {}
    U24, V24 = bm25(24); tastes["svd24"] = (U24[users] * V24[items]).sum(1)
    U8, V8 = bm25(8); tastes["svd8"] = (U8[users] * V8[items]).sum(1)
    Up, Vp = ppmi(16); tastes["ppmi16"] = (Up[users] * Vp[items]).sum(1)
    for j, p in enumerate(vfs):
        V = unit(np.load(p).astype(np.float64)); assert V.shape[0] >= NI, p
        U = unit(rocchio(V[:NI])); tastes[f"vf{j}"] = (U[users] * V[items]).sum(1)
    sel = [t for t in os.environ.get("TASTES", "").split(",") if t]           # e.g. TASTES=vf0,vf1,vf2 = production V files only
    if sel: tastes = {k: v for k, v in tastes.items() if k in sel}; assert tastes, sel
    print(side, "tastes", list(tastes), flush=True)

    # sharpness r2t in svd24 item space (unit item vectors, mean resultant length over the user's click keys)
    Rs = np.linalg.norm(rocchio(V24), axis=1); n = nk; Rbar2 = np.where(n > 0, (Rs / np.maximum(n, 1)) ** 2, 0)
    r2t = np.where(n >= 2, np.maximum(0, (n * Rbar2 - 1) / np.maximum(n - 1, 1)), 0.0)
    emk = T["e_ts"] < cut; uev = np.bincount(T["e_user"].astype(np.int64)[emk], minlength=NU).astype(float)
    ev_z = z(np.log1p(uev[users])); r2_z = z(r2t[users])

    forms = {}
    for name, t in tastes.items():
        c = t.reshape(-1, 10)
        f = {}
        for bta in BETAS:
            e = np.exp(bta * (c - c.max(1, keepdims=True))); f[f"sh{int(bta)}"] = (e / e.sum(1, keepdims=True)).ravel()
        srt = np.sort(c, 1); oth = np.where(c >= srt[:, -1:], srt[:, -2:-1], srt[:, -1:])   # max over the OTHER 9 items
        f["gap"] = (c - oth).ravel(); f["top"] = (c >= srt[:, -1:]).astype(float).ravel()
        f["rank"] = np.apply_along_axis(rankdata, 1, c).ravel()
        f["dmean"] = t
        for k, v in f.items():
            forms.setdefault(k, []).append(within(v))
    cols = {}
    for k, lst in forms.items():
        base = within(np.mean(lst, 0)); cols[k] = base
        cols[f"{k}_x_uev"] = within(base * ev_z); cols[f"{k}_x_r2"] = within(base * r2_z)
    return cols


# ------------------------------------------------------------------ gate (vincent_gate form)
y = Z["y_va"].astype(int); N = len(y); E = N // 10
GRID = np.array([-0.06, -0.04, -0.03, -0.02, -0.015, -0.01, -0.005, 0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06])
_r = np.random.default_rng(0); SPL = []
for _ in range(2):
    h = np.repeat(_r.random(E) < 0.5, 10); SPL += [h, ~h]
pr = lambda x: ndtri(rankdata(x) / (len(x) + 1))
B = None


def gate(c):
    ds, gs, out = [], [], np.zeros(N)
    for k, tr in enumerate(SPL):
        te = ~tr; g = float(GRID[int(np.argmax([AUC(y[tr], B[tr] + g * c[tr]) for g in GRID]))])
        ds.append(AUC(y[te], B[te] + g * c[te]) - AUC(y[te], B[te])); gs.append(g)
        if k >= 2: out[te] = (B + g * c)[te]
    return np.array(ds), gs, out


_BW = None


def boot(s, nb=1000):
    global _BW
    if _BW is None:
        r = np.random.default_rng(1); _BW = [np.repeat(np.bincount(r.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(nb)]

    def prep(sc):
        o = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o], return_inverse=True); return o, inv

    def wauc(p, w):
        o, inv = p; wo = w[o]; yo = y[o]
        wp = np.bincount(inv, wo * yo); wn = np.bincount(inv, wo * (1 - yo)); cn = np.cumsum(wn) - wn
        return ((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum())
    ps, pb = prep(s), prep(B); d = np.array([wauc(ps, w) - wauc(pb, w) for w in _BW])
    return float((d > 0).mean()), float(np.percentile(d, 10))


def run(item):
    k, c = item; ds, gs, out = gate(c); P, q = boot(out); return k, ds, gs, P, q


if __name__ == "__main__":
    bva = np.load(os.environ["BASE_VA"]).astype(np.float64).ravel(); assert len(bva) == N
    B = pr(bva); wB = within(B, std=False)
    va = build("va")
    comps = [p for p in os.environ.get("COMPS_VA", ",".join([
        "box/work/vin/vincent_pt3s2_va.npy", "box/work/gA/box2_gE_tb14max_va.npy", "box/work/joint/ixn_act_within_va.npy",
        "box/work/vin/vincent_agevi_va.npy"] + [f"box/work/gA/box1_gA_{c}_va.npy" for c in (
        "taste_r25_x_i_lclk_W", "taste_r25_x_u_lev_W", "i_lastclk_x_i_lastclk_E", "taste_r25_x_u_hc_E", "taste_b14_x_h_len_W")])).split(",")
             if p and os.path.exists(p)]
    W = {os.path.basename(p): within(np.load(p).astype(np.float64).ravel(), std=False) for p in comps}
    print("existing offsets found:", list(W), flush=True)
    betas, keep = {}, {}
    for k, c in va.items():
        bb = (c @ wB) / (wB @ wB); r = within(c - bb * wB); betas[k] = bb
        mx = max([abs(np.corrcoef(r, w)[0, 1]) for w in W.values()] + [0.0])
        print(f"{k:14s} corr(raw, within B176) {np.corrcoef(c, wB)[0, 1]:+.3f}  max|corr| to offsets {mx:.3f}", flush=True)
        if mx < 0.85: keep[k] = r
    with Pool(int(os.environ.get("NPROC", "8"))) as P:
        res = P.map(run, list(keep.items()))
    rows, wins = [], []
    for k, ds, gs, Pb, q in res:
        win = ds[2] > 0 and ds[3] > 0 and Pb >= 0.85 and q > 0
        line = (f"mia {k} within ADD on B176: select [{ds[0]*1e5:+.1f} {ds[1]*1e5:+.1f}] confirm [{ds[2]*1e5:+.1f} {ds[3]*1e5:+.1f}]e-5 "
                f"mean {ds.mean():+.6f} g {gs} confP {Pb:.3f} p10 {q:+.6f}{'  WIN' if win else ''}")
        print(line, flush=True); rows.append(line)
        if win: wins.append((Pb, k))
    # greedy stack of winners (sum of std columns, one shared g re-gated) - only adds a winner if confirm mean rises
    wins.sort(reverse=True); stack, best = [], None
    for _, k in wins:
        c = within(sum(keep[j] for j in stack + [k])); ds, gs, out = gate(c)
        if best is None or ds[2:].mean() > best[0][2:].mean():
            stack.append(k); best = (ds, gs, out)
    if stack:
        Pb, q = boot(best[2]); ds, gs = best[0], best[1]
        line = (f"mia STACK {'+'.join(stack)} on B176: select [{ds[0]*1e5:+.1f} {ds[1]*1e5:+.1f}] confirm [{ds[2]*1e5:+.1f} {ds[3]*1e5:+.1f}]e-5 "
                f"g {gs} confP {Pb:.3f} p10 {q:+.6f}")
        print(line, flush=True); rows.append(line)
    open(f"{OUT}/mia_reltaste.tsv", "w").write("\n".join(rows) + "\n")
    if not wins:
        print("no WIN; ev side not built"); sys.exit(0)
    bev = os.environ.get("BASE_EV"); wBe = within(pr(np.load(bev).astype(np.float64).ravel()), std=False) if bev else None
    ev = build("ev"); assert (EV["r_ev"] == EV["r_ev"]).all()
    outs = {k: (keep[k], ev[k]) for _, k in wins}
    if len(stack) > 1:
        outs["stack"] = (within(sum(keep[j] for j in stack)), None)
    for k, (cv, _) in list(outs.items()):
        if k == "stack":
            ce = within(sum(within(ev[j] - (betas[j] * wBe if wBe is not None else 0)) for j in stack))
        else:
            ce = within(ev[k] - (betas[k] * wBe if wBe is not None else 0))
        for side, v in (("va", cv), ("ev", ce)):
            p = f"{OUT}/mia_{k}_{side}.npy"; np.save(p, v.astype(np.float32))
            print(p, v.shape, hashlib.md5(open(p, "rb").read()).hexdigest()[:8], flush=True)
