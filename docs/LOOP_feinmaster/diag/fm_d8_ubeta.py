"""fm-discoverer round 8, F32 builder: F24's user posterior predictive with a PER-USER CHOICE SHARPNESS beta_u integrated
jointly with u, INSIDE the outside-option MNL (z = beta_u u.v, c 3.5), so beta_u moves both the within-slate shares and
P(any) (between-event). J6 (jules) puts a per-user beta in a conditional logit (clicked events only, no outside option,
within-only); F24 has a fixed beta 14. Prior log beta_u ~ N(log 14, BUA^2) sampled with u (proposal = vMF(u) x prior(beta)),
self-normalised IS weights = full likelihood of events < C4 + warm-up clicks (beta_u u.Sw).
Leak-free: events ts < C4 (labels + slates) and warm-up clicks h_ts < T0; val rows only scored (no labels used here).
Usage: python fm_d8_ubeta.py K KS SEED BUA   -> data/fm_d8_ubeta_K{K}_b{BUA}_s{SEED}_va.npy (pool order, predictive p)
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np, torch
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, say, T0, DAY, within_auc
from fm_cohorts import load_pool, val_cohorts, cohort_table
torch.set_num_threads(5)
K = int(sys.argv[1]) if len(sys.argv) > 1 else 96
KS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
BUA = float(sys.argv[4]) if len(sys.argv) > 4 else 0.45
B, c, d = float(_os.environ.get("FM_B", 14.0)), float(_os.environ.get("FM_C", 3.5)), 8  # F34: FM_B / FM_C override (default = F24)
TAG = _os.environ.get("FM_TAG", "")
C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
U = np.load(f"{_FMR}/data/fm_b2_joint_b14_U.npy"); V = torch.from_numpy(np.load(f"{_FMR}/data/fm_b2_joint_b14_V.npy").astype(np.float32))
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < C4)
eu_all = T["e_user"][pe].astype(np.int64)
so = np.argsort(eu_all, kind="stable"); pe = pe[so]; eu_all = eu_all[so]
Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32))
eoff = np.searchsorted(eu_all, np.arange(NU + 1))
# warm-up clicks (h_ts < T0), deduplicated by (user, item, minute) as in fm_b2_joint
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); m = T["h_ts"] < T0
k = np.unique((hu[m] * NI + T["h_item"][m]) * (1 << 22) + (T["h_ts"][m] - T0 + 30 * DAY) // 60)
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
Sw = torch.zeros(NU, 8).index_add_(0, wu, V[wi])                       # warm-up linear term: + B u.Sw
nwarm = torch.bincount(wu, minlength=NU)
say(f"events < C4 {len(pe)}, warm-up clicks {len(k)}")

Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
mu = torch.from_numpy(Un.astype(np.float32))
nod = (np.linalg.norm(U, axis=1) < 1e-6)
rng = np.random.default_rng(SEED)
mu_np = Un.copy(); mu_np[nod] = rng.standard_normal((nod.sum(), 8)); mu_np /= np.linalg.norm(mu_np, axis=1, keepdims=True)
mu = torch.from_numpy(mu_np.astype(np.float32))

# --- Laplace curvature at mu (tangent space): g.mu + tr(P H P)/7 ---
eu_t = torch.from_numpy(eu_all)
z = B * torch.einsum("ed,ekd->ek", mu[eu_t], V[Ce])
lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), c)], 1), 1)
p = torch.exp(z - lse[:, None])
Vc = V[Ce]
g = B * torch.zeros(NU, 8).index_add_(0, eu_t, ((Ye - p)[:, :, None] * Vc).sum(1)) + B * Sw
mvec = (p[:, :, None] * Vc).sum(1)
# tr(H) per event = B^2 (sum p |v|^2 - |m|^2); tangent part ~ 7/8 of it for isotropic items
trH = B ** 2 * torch.zeros(NU).index_add_(0, eu_t, (p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1))
kap = ((g * mu).sum(1) + trH * (7 / 8) / 7).numpy()
kap = np.clip(kap, 0.5, None) * KS
del z, lse, p, Vc, mvec
say(f"kappa quantiles {np.round(np.percentile(kap, [1, 10, 50, 90, 99]), 1)}")


def vmf(mu_b, kap_b, n):
    """Wood (1994) vMF sampler on S^{d-1}; mu_b (m,d), kap_b (m,), returns (m,n,d)."""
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


# --- importance sampling per user, in chunks ---
Bs = np.zeros((NU, K), np.float32); Us = np.zeros((NU, K, 8), np.float32); Wl = np.zeros((NU, K), np.float32); ess = np.zeros(NU)
CH = 3000
for a in range(0, NU, CH):
    b_ = min(NU, a + CH)
    S = torch.from_numpy(vmf(mu_np[a:b_], kap[a:b_], K))                 # (n,K,8)
    e0, e1 = eoff[a], eoff[b_]
    lu = torch.from_numpy(eu_all[e0:e1] - a)
    bs = torch.from_numpy((B * np.exp(BUA * rng.standard_normal((b_ - a, K)))).astype(np.float32))
    zz = bs[lu][:, :, None] * torch.einsum("ekd,eid->eki", S[lu], V[Ce[e0:e1]])
    l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
    lle = (Ye[e0:e1][:, None, :] * zz).sum(2) - l                         # (E,K)
    ll = torch.zeros(b_ - a, K).index_add_(0, lu, lle) + B * torch.einsum("nkd,nd->nk", S, Sw[a:b_])  # warm-up term at fixed beta 14 (linear in beta: unbounded)
    lq = torch.from_numpy(kap[a:b_].astype(np.float32))[:, None] * torch.einsum("nkd,nd->nk", S, mu[a:b_])
    lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
    Us[a:b_] = S.numpy(); Bs[a:b_] = bs.numpy(); Wl[a:b_] = w.numpy(); ess[a:b_] = (1 / (w ** 2).sum(1)).numpy()
say(f"IS done: ESS quantiles {np.round(np.percentile(ess, [1, 10, 50, 90]), 1)} of K={K}")

# --- val rows ---
y, ri, blend, rg = load_pool()
tu = T["r_user"][ri].astype(np.int64); ti = T["r_item"][ri].astype(np.int64)
eu_v = tu[::10]; it_v = torch.from_numpy(ti.reshape(-1, 10))
Vv = V[it_v]                                                              # (Ev,10,8)
Ev = len(eu_v); pred = np.zeros((Ev, 10)); pany = np.zeros(Ev); plug = np.zeros((Ev, 10)); pmean = np.zeros((Ev, 10))
for a in range(0, Ev, 4000):
    b_ = min(Ev, a + 4000); uu = eu_v[a:b_]
    S = torch.from_numpy(Us[uu]); w = torch.from_numpy(Wl[uu])
    zz = torch.from_numpy(Bs[uu])[:, :, None] * torch.einsum("nkd,nid->nki", S, Vv[a:b_])
    l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
    pk = torch.exp(zz - l[:, :, None])
    pr = (w[:, :, None] * pk).sum(1); pred[a:b_] = pr.numpy(); pany[a:b_] = pr.sum(1).numpy()
    um = (w[:, :, None] * S).sum(1); pmean[a:b_] = torch.einsum("nd,nid->ni", um, Vv[a:b_]).numpy()
    z1 = B * torch.einsum("nd,nid->ni", mu[uu], Vv[a:b_]); l1 = torch.logsumexp(torch.cat([z1, torch.full((len(z1), 1), c)], 1), 1)
    plug[a:b_] = (z1 - l1[:, None]).numpy()
pred = pred.ravel(); plug = plug.ravel(); pmean = pmean.ravel(); panyr = np.repeat(pany, 10)
np.save(f"{_FMR}/data/fm_d8_ubeta{TAG}_K{K}_b{BUA:g}_s{SEED}_va.npy", pred.astype(np.float32))
lp = np.log(pred + 1e-12)
std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
print(f"standalone global AUC: plug-in log p {AUC(y, plug):.5f}, Bayes pred {AUC(y, pred):.5f}; "
      f"within: plug {within_auc(plug, y):.4f}, Bayes {within_auc(pred, y):.4f}, post-mean u.v {within_auc(pmean, y):.4f}", flush=True)
print(f"event P(any) AUC for has-click: {AUC(y.reshape(-1, 10).max(1), pany):.4f}; corr(lp, plug) {np.corrcoef(lp, plug)[0, 1]:.4f}", flush=True)

eb = (Wl * Bs).sum(1); print(f"posterior mean beta_u quantiles {np.round(np.percentile(eb, [1, 10, 50, 90, 99]), 2)}", flush=True)
np.save(f"{_FMR}/data/fm_d8_ubeta{TAG}_K{K}_b{BUA:g}_s{SEED}_ebeta.npy", eb.astype(np.float32))
