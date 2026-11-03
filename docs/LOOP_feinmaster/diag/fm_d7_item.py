"""fm-discoverer round 7, F25 prototype: ITEM-side (and joint user x item) posterior-predictive click probability from the
joint MAP b14 model, as global / within columns over combo6. Targets rarely clicked items.

Item posterior: conditional likelihood of v_i with users at their MAP directions and the other slate items at their MAP
(per impression: y z_i - log(exp z_i + R), R = sum_{j != i} exp z_j + exp c), plus warm-up clicks as 14 v.u (uniform
prior on S^7). Sampled by self-normalised IS from a vMF at the MAP (kappa = 0.7 x tangent Laplace curvature).
User posterior: as fm_d7_bayes.py. Predictive: equal-weight resamples (K) of u and of each v, p = mean_k softmax(14 u_k.v_ik, c).
Leak-free: everything from events ts < C4 and history clicks < T0; val rows (>= C4) only scored; labels only in AUC / gate.
Usage: python fm_d7_item.py [K]
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np, torch
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, say, T0, DAY, within_auc
from fm_cohorts import load_pool, val_cohorts, cohort_table
torch.set_num_threads(10)
K = int(sys.argv[1]) if len(sys.argv) > 1 else 64
KS = 0.7; B, c, d = 14.0, 3.5, 8
C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
rng = np.random.default_rng(0)
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
U = np.load(f"{_FMR}/data/fm_b2_joint_b14_U.npy"); Vm = np.load(f"{_FMR}/data/fm_b2_joint_b14_V.npy").astype(np.float32)
V = torch.from_numpy(Vm)
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < C4)
eu_np = T["e_user"][pe].astype(np.int64); Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32))
eu_t = torch.from_numpy(eu_np)
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); m = T["h_ts"] < T0
k = np.unique((hu[m] * NI + T["h_item"][m]) * (1 << 22) + (T["h_ts"][m] - T0 + 30 * DAY) // 60)
wu_np = k // (NI * (1 << 22)); wi_np = (k // (1 << 22)) % NI
wu = torch.from_numpy(wu_np); wi = torch.from_numpy(wi_np)
Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
nod = np.linalg.norm(U, axis=1) < 1e-6
mu_np = Un.copy(); mu_np[nod] = rng.standard_normal((nod.sum(), 8)); mu_np /= np.linalg.norm(mu_np, axis=1, keepdims=True)
mu = torch.from_numpy(mu_np.astype(np.float32))
# pre-C4 item clicks (labels of events < C4 + warm-up), for the rare-item cohort
iclk = np.bincount(cand[pe][yev[pe] == 1], minlength=NI) + np.bincount(wi_np, minlength=NI)


def vmf(mu_b, kap_b, n):
    mm = len(kap_b); kk = np.repeat(kap_b, n)
    bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2)
    w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo))
        ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo)))
        w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0)
    v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    s = w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v
    return s.reshape(mm, n, d).astype(np.float32)


def resample(S, w):
    """equal-weight resample (n,K,8) by weights (n,K) -> (n,K,8)."""
    cw = np.cumsum(w, 1); cw[:, -1] = 1.0
    r = (rng.random((len(w), 1)) + np.arange(w.shape[1])[None]) / w.shape[1]       # systematic
    idx = np.minimum((r[:, :, None] > cw[:, None, :]).sum(2), w.shape[1] - 1)
    return np.take_along_axis(S, idx[:, :, None], 1)


# ---------- user side (as fm_d7_bayes.py) ----------
z = B * torch.einsum("ed,ekd->ek", mu[eu_t], V[Ce])
lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), c)], 1), 1)
p = torch.exp(z - lse[:, None]); Vc = V[Ce]
Sw = torch.zeros(NU, 8).index_add_(0, wu, V[wi])
g = B * torch.zeros(NU, 8).index_add_(0, eu_t, ((Ye - p)[:, :, None] * Vc).sum(1)) + B * Sw
mv = (p[:, :, None] * Vc).sum(1)
trH = B ** 2 * torch.zeros(NU).index_add_(0, eu_t, (p * (Vc ** 2).sum(2)).sum(1) - (mv ** 2).sum(1))
kapu = np.clip(((g * mu).sum(1) + trH / 8).numpy(), 0.5, None) * KS
del Vc, mv, g
so = np.argsort(eu_np, kind="stable"); eoff = np.searchsorted(eu_np[so], np.arange(NU + 1))
Ce_u, Ye_u, eu_u = Ce[so], Ye[so], eu_np[so]
Uk = np.zeros((NU, K, 8), np.float32)
for a in range(0, NU, 3000):
    b_ = min(NU, a + 3000); S = torch.from_numpy(vmf(mu_np[a:b_], kapu[a:b_], K)); e0, e1 = eoff[a], eoff[b_]
    lu = torch.from_numpy(eu_u[e0:e1] - a)
    zz = B * torch.einsum("ekd,eid->eki", S[lu], V[Ce_u[e0:e1]])
    l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
    ll = torch.zeros(b_ - a, K).index_add_(0, lu, (Ye_u[e0:e1][:, None, :] * zz).sum(2) - l) + B * torch.einsum("nkd,nd->nk", S, Sw[a:b_])
    lw = ll - torch.from_numpy(kapu[a:b_].astype(np.float32))[:, None] * torch.einsum("nkd,nd->nk", S, mu[a:b_])
    w = torch.softmax(lw, 1).numpy().astype(np.float64)
    Uk[a:b_] = resample(S.numpy(), w)
say("user samples done")

# ---------- item side: conditional likelihood, users at MAP direction ----------
lR = torch.log(torch.clamp(torch.exp(lse)[:, None] - torch.exp(z), min=1e-6))   # log(sum_{j!=i} e^zj + e^c), (E,10)
imp_i = Ce.reshape(-1).numpy(); imp_y = Ye.reshape(-1); imp_u = eu_t[:, None].expand(-1, 10).reshape(-1); imp_R = lR.reshape(-1)
imp_p = p.reshape(-1)
Si = torch.zeros(NI, 8).index_add_(0, wi, mu[wu])                     # warm-up: + B v.Si
Uimp = mu[imp_u]
it_t = torch.from_numpy(imp_i)
gi = B * torch.zeros(NI, 8).index_add_(0, it_t, (imp_y - imp_p)[:, None] * Uimp) + B * Si
trHi = B ** 2 * torch.zeros(NI).index_add_(0, it_t, imp_p * (1 - imp_p))
kapi = np.clip(((gi * V).sum(1) + trHi * 7 / 8 / 7 * 8 / 8).numpy(), 0.5, None) * KS
say(f"item kappa quantiles {np.round(np.percentile(kapi, [1, 10, 50, 90, 99]), 1)}")
si = np.argsort(imp_i, kind="stable"); ioff = np.searchsorted(imp_i[si], np.arange(NI + 1))
it_s = imp_i[si]; y_s = imp_y[si]; U_s = Uimp[si]; R_s = imp_R[si]
Vk = np.zeros((NI, K, 8), np.float32); essi = np.zeros(NI)
for a in range(0, NI, 2000):
    b_ = min(NI, a + 2000); S = torch.from_numpy(vmf(Vm[a:b_] / np.linalg.norm(Vm[a:b_], axis=1, keepdims=True), kapi[a:b_], K))
    e0, e1 = ioff[a], ioff[b_]; li = torch.from_numpy(it_s[e0:e1] - a)
    zz = B * torch.einsum("rkd,rd->rk", S[li], U_s[e0:e1])             # (R,K)
    lle = y_s[e0:e1][:, None] * zz - torch.logaddexp(zz, R_s[e0:e1][:, None])
    ll = torch.zeros(b_ - a, K).index_add_(0, li, lle) + B * torch.einsum("nkd,nd->nk", S, Si[a:b_])
    lw = ll - torch.from_numpy(kapi[a:b_].astype(np.float32))[:, None] * torch.einsum("nkd,nd->nk", S, V[a:b_] / V[a:b_].norm(dim=1, keepdim=True))
    w = torch.softmax(lw, 1); essi[a:b_] = (1 / (w ** 2).sum(1)).numpy()
    Vk[a:b_] = resample(S.numpy(), w.numpy().astype(np.float64))
say(f"item samples done; ESS quantiles {np.round(np.percentile(essi, [1, 10, 50, 90]), 1)} of K={K}")
del z, lse, p, lR, Uimp, U_s, R_s

# ---------- val rows ----------
y, ri, blend, rg = load_pool()
s0 = np.load("/home/reddy/fm_combo_va/combo6_va.npy").astype(np.float64); assert len(s0) == len(y)
tu = T["r_user"][ri].astype(np.int64); ti = T["r_item"][ri].astype(np.int64)
eu_v = tu[::10]; itv = ti.reshape(-1, 10); Ev = len(eu_v)
P = {n: np.zeros((Ev, 10)) for n in ("item", "joint", "user", "plug")}
for a in range(0, Ev, 2000):
    b_ = min(Ev, a + 2000); uu = eu_v[a:b_]; ii = itv[a:b_]
    Su = torch.from_numpy(Uk[uu]); Sv = torch.from_numpy(Vk[ii])          # (n,K,8), (n,10,K,8)
    Vmap = V[torch.from_numpy(ii)]; Vmap = Vmap / Vmap.norm(dim=2, keepdim=True); mu_b = mu[uu]
    def pr(zz):  # zz (n,K,10)
        l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
        return torch.exp(zz - l[:, :, None]).mean(1).numpy()
    P["item"][a:b_] = pr(B * torch.einsum("nd,nikd->nki", mu_b, Sv))
    P["joint"][a:b_] = pr(B * torch.einsum("nkd,nikd->nki", Su, Sv))
    P["user"][a:b_] = pr(B * torch.einsum("nkd,nid->nki", Su, Vmap))
    P["plug"][a:b_] = pr(B * torch.einsum("nd,nid->ni", mu_b, Vmap)[:, None, :])
for n in P:
    P[n] = P[n].ravel()
np.save(f"{_FMR}/data/fm_d7_item_joint_va.npy", P["joint"].astype(np.float32))
L = {n: np.log(P[n] + 1e-12) for n in P}
for n in P:
    print(f"  {n:6s}: global {AUC(y, P[n]):.5f} within {within_auc(P[n], y):.4f}", flush=True)
std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
G = Gate(y, s0, len(y) // 10)
print(f"\nResiduals over combo6 (base fold AUCs {np.round(G.base, 5)}):", flush=True)
G.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control (within)")
G.one(std(np.random.default_rng(2).standard_normal(len(y))), "noise control (global)")
G.one(std(L["plug"]), "plug-in log p (uncentred)")
G.one(std(L["user"]), "user-Bayes log p (uncentred)")
G.one(std(L["item"]), "item-Bayes log p (uncentred)")
_, _, oj = G.one(std(L["joint"]), "joint user x item Bayes log p (uncentred)")
G.one(std(L["joint"] - L["plug"]), "joint Bayes - plug-in (uncentred)")
G.one(cen(L["item"]), "cen(item-Bayes log p)")
G.one(cen(L["item"] - L["plug"]), "cen(item-Bayes - plug-in)")
G.one(cen(L["joint"]), "cen(joint Bayes log p)")
rare = iclk[ti] <= 5
G.one(cen(L["item"] - L["plug"]) * rare, "cen(item-Bayes - plug) x 1[item clicks <= 5]")
coh, cv = val_cohorts(T, ri)
coh["h0_4"] = cv["hl"] <= 4; coh["rare_item<=5"] = rare
for line in cohort_table(y, {"combo6": s0, "+jointBayes": oj}, coh):
    print(line, flush=True)
say("finished")
