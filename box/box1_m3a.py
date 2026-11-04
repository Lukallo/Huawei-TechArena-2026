#!/usr/bin/env python3
"""box1 M3a (pre-registered 18:4x): continuous L22 = reduced-rank logistic CTR model with POOLED users.
  logit P(click | u, i) = b0 + b_i + (U_u A) . Q_i,  U_u in R^20 = user's impression-share profile over l22.py's NMF-20 groups
  (built exactly as l22.py lines 31-36, SRC=imp: pre-cut impressions + target-row impressions, label-free; NMF cache of the same mode / seed).
Fit on pre-cut train rows only (rts < CUT); lambda in {1e-6, 1e-5, 1e-4} chosen by logloss on a held-out 10 % of pre-cut EVENTS (rng 0);
Adam lr 0.01, batch 200k, <= 20 epochs, early stop patience 2 on the held-out logloss. Rank 8.
Columns at the target rows: primary = interaction (U_u A).Q_i ; secondary = full logit.
  python box/box1_m3a.py MODE SEED   ->  box/work/m3a/m3a_{int,full}_s{SEED}_{MODE}.npy (l22.py row orders: va pool va_rowidx, d6 box5_d6_rows,
  ev POOL ev_rowid)"""
import os, sys, time
import numpy as np, scipy.sparse as sp, torch
mode, SEED = sys.argv[1], int(sys.argv[2]); NU, NI, G, R = 54456, 50000, 20, 8
torch.set_num_threads(int(os.environ.get("NT", 4))); torch.manual_seed(SEED)
L = "/home/dcvetkovic/work/nesto/l22run/data"; OUT = "box/work/m3a"; os.makedirs(OUT, exist_ok=True)
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s] {mode} s{SEED}", *a, flush=True)
T = np.load(L + "/train.npz"); ets, ev, it, us, yy = T["e_ts"], T["r_ev"], T["r_item"], T["r_user"], T["r_click"].astype(np.float32)
rts = ets[ev]; P = np.load(L + "/r8/pool_r6_rg.npz", allow_pickle=True)
if mode == "d6":
    CUT = 1737849600; ridx = np.load(L + "/r8/d6/box5_d6_rows.npy").astype(np.int64); tu, ti = us[ridx], it[ridx]
elif mode == "va":
    CUT = 1737676800; ridx = P["va_rowidx"]; tu, ti = us[ridx], it[ridx]
else:
    CUT = 1737936000; E = np.load(L + "/eval.npz", allow_pickle=True)
    ix = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}; perm = np.array([ix[r] for r in P["ev_rowid"].astype(str)]); tu, ti = E["r_user"][perm], E["r_item"][perm]
pre = rts < CUT
g = np.load(L + f"/r8/d6/lev2_nmfg_{mode}_s{SEED}_g{G}.npy")
uidx = np.r_[us[pre], tu]; gg = np.r_[g[it[pre]], g[ti]]
U = sp.csr_matrix((np.ones(len(uidx), np.float32), (uidx, gg)), shape=(NU, G)).toarray(); U = U / np.maximum(U.sum(1, keepdims=True), 1)
pu, pi, py, pe = us[pre].astype(np.int64), it[pre].astype(np.int64), yy[pre], ev[pre]
hold = np.random.default_rng(0).random(int(ev.max()) + 1) < 0.10; hm = hold[pe]
say(f"pre rows {pre.sum():,} (hold {hm.mean():.3f}), targets {len(tu):,}, click rate {py.mean():.4f}")
Ut = torch.as_tensor(U, dtype=torch.float32)
def fit(lam):
    torch.manual_seed(SEED)
    b0 = torch.nn.Parameter(torch.tensor(float(np.log(py.mean() / (1 - py.mean()))))); bi = torch.nn.Parameter(torch.zeros(NI))
    A = torch.nn.Parameter(0.1 * torch.randn(G, R)); Q = torch.nn.Parameter(0.1 * torch.randn(NI, R))
    opt = torch.optim.Adam([b0, bi, A, Q], lr=0.01)
    tr = np.flatnonzero(~hm); te = np.flatnonzero(hm); rng = np.random.default_rng(SEED)
    tu_, ti_, ty_ = torch.as_tensor(pu[te]), torch.as_tensor(pi[te]), torch.as_tensor(py[te])
    def logit(u, i): return b0 + bi[i] + ((Ut[u] @ A) * Q[i]).sum(1)
    best, bad, state = np.inf, 0, None
    for ep in range(20):
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 200000)):
            u, i, y = torch.as_tensor(pu[b]), torch.as_tensor(pi[b]), torch.as_tensor(py[b])
            z = logit(u, i); loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + lam * ((Q[i] ** 2).sum(1) + bi[i] ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): hl = float(torch.nn.functional.binary_cross_entropy_with_logits(logit(tu_, ti_), ty_))
        if hl < best - 1e-6: best, bad, state = hl, 0, [x.detach().clone() for x in (b0, bi, A, Q)]
        else:
            bad += 1
            if bad >= 2: break
    return best, ep + 1, state
res = {lam: fit(lam) for lam in (1e-6, 1e-5, 1e-4)}
for lam, (hl, ne, _) in res.items(): say(f"lambda {lam:g}: held-out logloss {hl:.6f} ({ne} epochs)")
lam = min(res, key=lambda k: res[k][0]); b0, bi, A, Q = res[lam][2]
with torch.no_grad():
    u, i = torch.as_tensor(tu.astype(np.int64)), torch.as_tensor(ti.astype(np.int64))
    inter = ((Ut[u] @ A) * Q[i]).sum(1).numpy(); full = (b0 + bi[i]).numpy() + inter
np.save(f"{OUT}/m3a_int_s{SEED}_{mode}.npy", inter.astype(np.float32)); np.save(f"{OUT}/m3a_full_s{SEED}_{mode}.npy", full.astype(np.float32))
say(f"chosen lambda {lam:g}; saved; int sd {inter.std():.4f}, full sd {full.std():.4f}")
