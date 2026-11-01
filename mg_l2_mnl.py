"""loop-magpie L2: exact-likelihood refinement of L1's signed-ALS factors.
11-way slate softmax (10 shown items + per-user no-click utility c_u) on every pre-cutoff slate, plus sampled softmax
(9 uniform random negatives) for pre-cutoff history-log clicks; free users; Adam, L2 tied to the warm start.
Warm start: data/mg_l1_PQ_<L1TAG>.npz from mg_l1_sals.py MODE=raw SAVE_PQ=1 (fit at the VAL_DAY=4 cutoff).
Reports raw AUC / within-AUC / within Spearman vs the r6_rg blend, rglgb and L1 raw after each epoch.
Leak: only slates with e_ts < C4 and history entries with h_ts < C4; pool rows are each user's first post-cutoff event and
carry no post-cutoff history, so no fold-in is needed for them.
  env: L1TAG, EP (epochs, 6), LR (0.003), GAM (tie-to-warm-start weight, 1e-3), HW (history loss weight, 1.0), BS (4096)
"""
import os, time
import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

torch.manual_seed(0); torch.set_num_threads(int(os.environ.get("NT", 6)))
D = "data"; C4 = 1737676800
L1TAG = os.environ.get("L1TAG", "K16_A0.3_L3.0_W0.1_B0_svd")
EP = int(os.environ.get("EP", 6)); LR = float(os.environ.get("LR", 0.003)); GAM = float(os.environ.get("GAM", 1e-3))
HW = float(os.environ.get("HW", 1.0)); BS = int(os.environ.get("BS", 4096)); OUTN = os.environ.get("OUTN", "mg_l2")
t0 = time.time()
z = np.load(f"{D}/train.npz"); PZ = np.load("C:/Users/luka/magpie_pool/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = 54456, 50000
y = PZ["y_va"].astype(np.int8); ri = PZ["va_rowidx"]
rk = lambda v: rankdata(v) / len(v)
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
blend = rk(sum(W0[n] * rk(PZ[f"va_{n}"]) for n in W0)); rg = PZ["va_rglgb"]


def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)


def within_spearman(a, b):
    Ar = rankdata(a.reshape(-1, 10), axis=1); Br = rankdata(b.reshape(-1, 10), axis=1)
    Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
    den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
    return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())


def within_auc(s):
    S = s.reshape(-1, 10); Y = y.reshape(-1, 10); has = Y.sum(1) == 1
    S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


W = np.load(f"{D}/mg_l1_PQ_{L1TAG}.npz"); P0 = torch.tensor(W["P"]); Q0 = torch.tensor(W["Q"])
vu = torch.tensor(r_user[ri].astype(np.int64)); vi = torch.tensor(r_item[ri].astype(np.int64))
l1raw = (P0[vu] * Q0[vi]).sum(1).numpy().astype(np.float64)


def report(name, s):
    log(f"{name:24s} AUC {roc_auc_score(y, s):.5f} within-AUC {within_auc(s):.4f} | within Spearman vs blend "
        f"{within_spearman(s, blend):.4f} vs rglgb {within_spearman(s, rg):.4f} vs L1raw {within_spearman(s, l1raw):.4f}")


report("L1 raw (warm start)", l1raw)
# pre-cutoff slates: (n_ev, 10) items, clicked position (10 = no click)
pre = np.where(e_ts < C4)[0]
ord_ev = np.argsort(r_ev, kind="stable").reshape(-1, 10)[pre]
S_it = torch.tensor(r_item[ord_ev].astype(np.int64)); S_u = torch.tensor(e_user[pre].astype(np.int64))
clk = r_click[ord_ev]; S_y = torch.tensor(np.where(clk.sum(1) > 0, clk.argmax(1), 10).astype(np.int64))
ev_of_h = np.repeat(np.arange(len(e_user)), np.diff(h_off)); hk = h_ts < C4
hp = np.unique(e_user[ev_of_h[hk]].astype(np.int64) * NI + h_item[hk])
H_u = torch.tensor(hp // NI); H_i = torch.tensor(hp % NI)
log(f"slates {len(pre)} (no-click {float((S_y == 10).float().mean()):.3f}), history pairs {len(hp)}")

P = torch.nn.Parameter(P0.clone()); Q = torch.nn.Parameter(Q0.clone())
bi = torch.nn.Parameter(torch.zeros(NI))
# per-user no-click utility, init at log-odds that matches the base rate under the warm start
cu = torch.nn.Parameter(torch.full((NU,), 1.0))
opt = torch.optim.Adam([P, Q, bi, cu], lr=LR)
nS, nH = len(S_y), len(H_u); g = torch.Generator().manual_seed(0)
for ep in range(EP):
    ps = torch.randperm(nS, generator=g); ph = torch.randperm(nH, generator=g); nb = (nS + BS - 1) // BS; hb = (nH + nb - 1) // nb
    tot = 0.0
    for b in range(nb):
        j = ps[b * BS:(b + 1) * BS]; u = S_u[j]; it = S_it[j]
        s = (P[u][:, None, :] * Q[it]).sum(-1) + bi[it]
        logits = torch.cat([s, cu[u][:, None]], 1)
        loss = torch.nn.functional.cross_entropy(logits, S_y[j])
        k = ph[b * hb:(b + 1) * hb]
        if len(k) and HW > 0:
            hu_, hi_ = H_u[k], H_i[k]; neg = torch.randint(0, NI, (len(k), 9), generator=g)
            cand = torch.cat([hi_[:, None], neg], 1)
            hs = (P[hu_][:, None, :] * Q[cand]).sum(-1) + bi[cand]
            loss = loss + HW * torch.nn.functional.cross_entropy(hs, torch.zeros(len(k), dtype=torch.long))
        reg = GAM * (((P - P0) ** 2).sum() + ((Q - Q0) ** 2).sum()) / len(j)
        opt.zero_grad(); (loss + reg).backward(); opt.step(); tot += float(loss)
    with torch.no_grad():
        sv = ((P[vu] * Q[vi]).sum(1) + bi[vi]).numpy().astype(np.float64)
    log(f"epoch {ep} loss {tot / nb:.4f}")
    report(f"L2 ep{ep} p.q+b", sv)
np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/mg_l2_Rva.npy", ri)
torch.save(dict(P=P.detach(), Q=Q.detach(), bi=bi.detach(), cu=cu.detach()), f"{D}/{OUTN}_PQ.pt")
log(f"saved data/{OUTN}_va.npy")
