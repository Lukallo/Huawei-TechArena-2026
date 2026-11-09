#!/usr/bin/env python3
"""box1 GRID A (Marsellus 01:37, brute-force mode): within-slate (and event-mean) interaction offsets on the P5 base.
Features (val rows, pool va_rowidx order, all label-free and strictly < C4): taste (R25 Rocchio cos, joint-b14 U.V, production sphfit
Rocchio cos), item log-clicks, log-impressions, beta CTR, age (h since first impression), last-click recency, user log-events,
log-clicks, beta has-click rate, h since last event, h since last click, history length, repeat flag, warm-up share. Every pair x*y of
z-scored features -> arm W (product demeaned within event, residualised on the within parts of P5's offsets f24 / R102 / r95 / W6b)
and arm E (event mean of the product, residualised on those offsets' event means). Protocol: house halves rng(0), rep 0 (halves 0, 1)
SELECT, rep 1 (halves 2, 3) CONFIRM: g by grid on each train half, delta on its test half; winner = positive on both confirm halves AND
confirm-halves event bootstrap P(delta > 0) >= 0.85. Writes box/work/gridA/gridA_table.tsv (+ winners' columns).
  python box/box1_gridA.py [NPROC]
"""
import os, sys, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
C4 = 1737676800; NI = 50000; W = "box/work/combo13"; OUT = os.environ.get("OUT", "box/work/gridA3"); os.makedirs(OUT, exist_ok=True)
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; n = len(y); E = n // 10
T = np.load("data/train.npz"); r_ev, r_u, r_i, r_c, ets, eu = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"], T["e_user"].astype(np.int64)
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); pre = ets[r_ev] < C4; rt = ets[r_ev]
hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hk = T["h_ts"] < C4; hi = T["h_item"].astype(np.int64)
cu = np.r_[hu[hk], r_u[pre & (r_c == 1)]]; ci = np.r_[hi[hk], r_i[pre & (r_c == 1)]]; ct = np.r_[T["h_ts"][hk], rt[pre & (r_c == 1)]]
NU = int(max(cu.max(), eu.max())) + 1
def rocchio(Vm):
    Us = np.zeros((NU, Vm.shape[1])); np.add.at(Us, cu, Vm[ci]); return unit(Us)
u, i, ev = r_u[vri], r_i[vri], r_ev[vri]; te = ets[ev]
F = {}
V25 = unit(np.load("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64)); F["taste_r25"] = (rocchio(V25)[u] * V25[i]).sum(1)
jb = np.load("box/work/wolfin/up/wolfin_joint_b14_c4.npz"); Ub, Vb = jb["U"].astype(np.float64), unit(jb["V"].astype(np.float64)); F["taste_b14"] = (Ub[u] * Vb[i]).sum(1)
Vs = unit(np.load("box/work/k24/sphfit_c1737676800_k24_lw.npy").astype(np.float64)); F["taste_sph"] = (rocchio(Vs)[u] * Vs[i]).sum(1)
imp = np.bincount(r_i[pre], minlength=NI).astype(float); clk = np.bincount(r_i[pre], weights=r_c[pre].astype(float), minlength=NI)
F["i_lclk"] = np.log1p(clk)[i]; F["i_limp"] = np.log1p(imp)[i]; F["i_ctr"] = ((clk + 0.063 * 50) / (imp + 50))[i]
first = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(first, r_i[pre], rt[pre]); F["i_age"] = np.where(first[i] < te, np.log1p((te - first[i]) / 3600), 0.0)
lastic = np.full(NI, -1, np.int64); np.maximum.at(lastic, r_i[pre & (r_c == 1)], rt[pre & (r_c == 1)]); F["i_lastclk"] = np.where(lastic[i] > 0, np.log1p((te - lastic[i]) / 3600), np.log1p(1000))
nev = np.bincount(eu[ets < C4], minlength=NU).astype(float); F["u_lev"] = np.log1p(nev)[u]
F["u_lclk"] = np.log1p(np.bincount(cu, minlength=NU))[u]
o = np.argsort(r_ev, kind="stable"); hc_ev = r_c[o].reshape(-1, 10).max(1); pe = ets < C4
hcn = np.bincount(eu[pe], weights=hc_ev[pe].astype(float), minlength=NU); F["u_hc"] = ((hcn + 0.63 * 9) / (nev + 9))[u]
lastev = np.full(NU, -1, np.int64); np.maximum.at(lastev, eu[pe], ets[pe]); F["u_hlastev"] = np.where(lastev[u] > 0, np.log1p((te - lastev[u]) / 3600), np.log1p(1000))
lastc = np.full(NU, -1, np.int64); np.maximum.at(lastc, cu, ct); F["u_hlastclk"] = np.where(lastc[u] > 0, np.log1p((te - lastc[u]) / 3600), np.log1p(1000))
F["h_len"] = np.log1p(np.diff(T["h_off"])[ev].astype(float))
off = T["h_off"]; rep = np.zeros(n)
for k in range(0, n, 10):
    e = ev[k]; rep[k:k + 10] = np.isin(i[k:k + 10], hi[off[e]:off[e + 1]])
F["rep"] = rep
T0 = 1737331200; warm = np.bincount(hu[T["h_ts"] < T0], minlength=NU).astype(float); F["u_warm"] = (warm / np.maximum(np.bincount(cu, minlength=NU), 1))[u]
names = list(F); zs = lambda x: (x - x.mean()) / (x.std() + 1e-12); Fz = {k: zs(v) for k, v in F.items()}
Fz["taste_avg"] = zs(Fz["taste_r25"] + Fz["taste_b14"] + Fz["taste_sph"]); NT_ = [k for k in names if not k.startswith("taste")]
print(f"{len(names)} features: {names}", flush=True)
# P5 base and its offsets (for the staircase)
def load(path, rows=None):
    v = np.load(path).ravel().astype(float)
    if rows is None: return v
    r = np.load(rows); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    out = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)]); return np.where(np.isnan(out), np.nanmedian(out), out)
zst = lambda v: zs(ndtri(rankdata(v) / (len(v) + 1)))
emean = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
offs = [load(f"{W}/fm_f24_va.npy"), load(f"{W}/box3_r102_va.npy"), zst(load(f"{W}/box5_r95clogit_va.npy", f"{W}/box5_r95clogit_Rva.npy")), load(f"{W}/wolf_w6b_va.npy"), load(f"{W}/box3_B176_off_va.npy")]
OW = np.column_stack([o_ - emean(o_) for o_ in offs]); OE = np.column_stack([np.ones(E)] + [o_.reshape(-1, 10).mean(1) for o_ in offs])
base = np.load(os.environ.get("BASE", f"{W}/box3_B176_va.npy")).ravel().astype(float)
rng = np.random.default_rng(0); halves = [np.repeat(rng.random(E) < 0.5, 10) for _ in range(2)]
G = [-0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03]
b0 = {}
for rp in range(2):
    for side in (0, 1):
        trm = halves[rp] if side == 0 else ~halves[rp]; b0[(rp, side)] = roc_auc_score(y[~trm], base[~trm])
def column(a, b, arm):
    p = Fz["taste_avg"] * Fz[a[3:]] * Fz[b] if a.startswith("T3_") else Fz[a] * Fz[b]
    if arm == "W":
        c = p - emean(p); beta = np.linalg.lstsq(OW, c, rcond=None)[0]; c = c - OW @ beta
    else:
        pe_ = p.reshape(-1, 10).mean(1); beta = np.linalg.lstsq(OE, pe_, rcond=None)[0]; c = np.repeat(pe_ - OE @ beta, 10)
    return zs(c)
def evaluate(job):
    a, b, arm = job; c = column(a, b, arm); res = []
    for rp in range(2):
        for side in (0, 1):
            tr = halves[rp] if side == 0 else ~halves[rp]; te_ = ~tr
            g = max(G, key=lambda gg: roc_auc_score(y[tr], base[tr] + gg * c[tr]))
            res.append((g, roc_auc_score(y[te_], base[te_] + g * c[te_]) - b0[(rp, side)]))
    return a, b, arm, res
if __name__ == "__main__":
    DIS = {"i_lclk", "i_ctr", "i_limp", "u_lev", "u_lclk", "h_len"}   # pop x taste and user-evidence x taste are in B176 already (pt3s2, R146, ixn_act)
    jobs = [("taste_avg", b, arm) for b in NT_ if b not in DIS for arm in ("W", "E")] + [("T3_" + a, b, arm) for a, b in itertools.combinations_with_replacement(NT_, 2) for arm in ("W", "E")] + [(a, b, arm) for a, b in itertools.combinations_with_replacement(NT_, 2) for arm in ("W", "E")]
    print(f"{len(jobs)} columns (pairs incl. squares x 2 arms)", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 48) as pool:
        out = pool.map(evaluate, jobs, chunksize=2)
    rows = []
    for a, b, arm, res in out:
        sel = [r[1] for r in res[:2]]; con = [r[1] for r in res[2:]]
        rows.append(dict(x=a, y=b, arm=arm, sel_mean=np.mean(sel), sel_pos=sum(d > 0 for d in sel), con_mean=np.mean(con), con_pos=sum(d > 0 for d in con),
                         g=";".join(f"{r[0]:g}" for r in res), all4=np.mean([r[1] for r in res])))
    tab = pd.DataFrame(rows).sort_values("sel_mean", ascending=False); tab.to_csv(f"{OUT}/gridA_table.tsv", sep="\t", index=False)
    print(tab.head(25).to_string(index=False), flush=True)
    # confirm stage: selected = positive on both select halves; winner = positive on both confirm halves + confirm bootstrap P >= 0.85
    cand = tab[(tab.sel_pos == 2) & (tab.con_pos == 2)]
    print(f"\nselected (2/2 select) {int((tab.sel_pos == 2).sum())}, of which positive on both confirm halves {len(cand)}", flush=True)
    def wauc(sc, w):
        o_ = np.argsort(sc, kind="mergesort"); u_, inv = np.unique(sc[o_], return_inverse=True)
        wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
        return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
    g_ = np.random.default_rng(1); Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
    for _, r in cand.iterrows():
        c = column(r.x, r.y, r.arm); gs = [float(v) for v in r.g.split(";")][2:]
        stitched = base.copy(); trm = halves[1]
        stitched[~trm] = (base + gs[0] * c)[~trm]; stitched[trm] = (base + gs[1] * c)[trm]
        ds = np.array([wauc(stitched, w) - wauc(base, w) for w in Wb]); P = (ds > 0).mean()
        print(f"CONFIRM {r.x} x {r.y} [{r.arm}]: select {r.sel_mean:+.6f}, confirm {r.con_mean:+.6f}, confirm-halves bootstrap P {P:.3f}, p10 {np.percentile(ds, 10):+.6f} -> {'WINNER' if P >= 0.85 else 'no'}", flush=True)
        if P >= 0.85: np.save(f"{OUT}/win_{r.x}_x_{r.y}_{r.arm}_va.npy", c.astype(np.float32))
