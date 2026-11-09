"""fm-executor F24 eval build: user posterior-predictive p (vMF IS on S^7, joint b14 MNL, c = 3.5, outside option) for eval.npz
rows, same estimator as fm_d7_bayes.py, eval cutoff C7 (copy of fm_a2_joint.py ev data recipe).
  U, V: data/fm_b2_joint_b14_ev_{U,V}.npy (fm_a2_joint.py 14 _ ev, fitted on all train events < C7).
  Posterior likelihood: all train events (e_ts < C7, exact 11-way MNL) + warm-up keys = train histories h_ts < T0 PLUS eval.npz
  history clicks strictly before their own eval event, keyed (user, item, minute), deduped against the train warm-up and
  labelled train clicks (A2 recipe).
Runs (K, kappa scale, seed) = (96, 0.7, 0), (96, 0.5, 2), (192, 0.7, 1) as the val caches; p averaged over runs, then log.
Writes data/fm_f24_ev_lp.npy (raw log mean p) and data/fm_f24_ev.npy = std over eval rows, both in eval.npz row order.
Leak-free: train labels/impressions all < C7 <= every eval event; eval history clicks strictly before each eval event;
eval slates only as scored candidates (their own softmax denominator); no eval labels exist / used.
"""
import sys, os as _os
_FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
import numpy as np, torch, time
from scipy.stats import spearmanr
torch.set_num_threads(10)
t00 = time.time(); say = lambda *x: print(f"[{time.time() - t00:5.0f}s]", *x, flush=True)
T0, DAY = 1737331200, 86400
B, c, d = 14.0, 3.5, 8
CUT = T0 + 7 * DAY; NU, NI = 54456, 50000
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
E = np.load(f"{_FMR}/data/eval.npz"); E = {k: E[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
U = np.load(f"{_FMR}/data/fm_b2_joint_b14_ev_U.npy"); V = torch.from_numpy(np.load(f"{_FMR}/data/fm_b2_joint_b14_ev_V.npy").astype(np.float32))
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < CUT)
eu_all = T["e_user"][pe].astype(np.int64)
so = np.argsort(eu_all, kind="stable"); pe = pe[so]; eu_all = eu_all[so]
Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32))
eoff = np.searchsorted(eu_all, np.arange(NU + 1))
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); m = T["h_ts"] < T0
k = np.unique(key(hu[m], T["h_item"][m], T["h_ts"][m]))
xu = np.repeat(E["e_user"].astype(np.int64), np.diff(E["h_off"])); xts = np.repeat(E["e_ts"], np.diff(E["h_off"]))
mm = E["h_ts"] < xts
ke = np.unique(key(xu[mm], E["h_item"][mm], E["h_ts"][mm]))
c1 = T["r_click"] == 1; kl = np.unique(key(T["r_user"][c1], T["r_item"][c1], T["e_ts"][T["r_ev"][c1]]))
add = np.setdiff1d(ke, np.union1d(k, kl)); k = np.union1d(k, add)
say(f"events < C7 {len(pe)}, warm-up keys {len(k)} (eval-new {len(add)}), eval hist strictly-before frac {mm.mean():.6f}")
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
Sw = torch.zeros(NU, 8).index_add_(0, wu, V[wi])

Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
nod = (np.linalg.norm(U, axis=1) < 1e-6)
eu_t = torch.from_numpy(eu_all)

# eval rows grouped by event
oe = np.argsort(E["r_ev"], kind="stable"); assert (E["r_ev"][oe].reshape(-1, 10) == np.arange(len(E["e_ts"]))[:, None]).all()
ue = E["e_user"].astype(np.int64)
it_e = torch.from_numpy(E["r_item"][oe].reshape(-1, 10).astype(np.int64)); Vv = V[it_e]; Ev = len(ue)
assert (E["r_user"][oe].reshape(-1, 10) == ue[:, None]).all()
say(f"eval events {Ev}, users {len(np.unique(ue))}, with U=0 {int(nod[np.unique(ue)].sum())}")


def run(K, KS, SEED):
    rng = np.random.default_rng(SEED)
    mu_np = Un.copy(); mu_np[nod] = rng.standard_normal((nod.sum(), 8)); mu_np /= np.linalg.norm(mu_np, axis=1, keepdims=True)
    mu = torch.from_numpy(mu_np.astype(np.float32))
    z = B * torch.einsum("ed,ekd->ek", mu[eu_t], V[Ce])
    lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), c)], 1), 1)
    p = torch.exp(z - lse[:, None]); Vc = V[Ce]
    g = B * torch.zeros(NU, 8).index_add_(0, eu_t, ((Ye - p)[:, :, None] * Vc).sum(1)) + B * Sw
    mvec = (p[:, :, None] * Vc).sum(1)
    trH = B ** 2 * torch.zeros(NU).index_add_(0, eu_t, (p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1))
    kap = np.clip(((g * mu).sum(1) + trH * (7 / 8) / 7).numpy(), 0.5, None) * KS
    del z, lse, p, Vc, mvec

    def vmf(mu_b, kap_b, n):
        mmn = len(kap_b); kk = np.repeat(kap_b, n)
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
        return s.reshape(mmn, n, d).astype(np.float32)

    Us = np.zeros((NU, K, 8), np.float32); Wl = np.zeros((NU, K), np.float32); ess = np.zeros(NU)
    CH = 3000
    for a in range(0, NU, CH):
        b_ = min(NU, a + CH)
        S = torch.from_numpy(vmf(mu_np[a:b_], kap[a:b_], K))
        e0, e1 = eoff[a], eoff[b_]
        lu = torch.from_numpy(eu_all[e0:e1] - a)
        zz = B * torch.einsum("ekd,eid->eki", S[lu], V[Ce[e0:e1]])
        l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
        lle = (Ye[e0:e1][:, None, :] * zz).sum(2) - l
        ll = torch.zeros(b_ - a, K).index_add_(0, lu, lle) + B * torch.einsum("nkd,nd->nk", S, Sw[a:b_])
        lq = torch.from_numpy(kap[a:b_].astype(np.float32))[:, None] * torch.einsum("nkd,nd->nk", S, mu[a:b_])
        lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
        Us[a:b_] = S.numpy(); Wl[a:b_] = w.numpy(); ess[a:b_] = (1 / (w ** 2).sum(1)).numpy()
    say(f"run K{K} ks{KS:g} s{SEED}: kappa q {np.round(np.percentile(kap, [1, 10, 50, 90, 99]), 1)}, ESS q {np.round(np.percentile(ess, [1, 10, 50, 90]), 1)}")
    pred = np.zeros((Ev, 10))
    for a in range(0, Ev, 4000):
        b_ = min(Ev, a + 4000); uu = ue[a:b_]
        S = torch.from_numpy(Us[uu]); w = torch.from_numpy(Wl[uu])
        zz = B * torch.einsum("nkd,nid->nki", S, Vv[a:b_])
        l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
        pred[a:b_] = (w[:, :, None] * torch.exp(zz - l[:, :, None])).sum(1).numpy()
    out = np.empty(len(oe)); out[oe] = pred.ravel()          # back to eval.npz row order
    return out


P = np.stack([run(96, 0.7, 0), run(96, 0.5, 2), run(192, 0.7, 1)])
LP = np.log(P + 1e-12)
print("eval run-to-run corr of log p:", np.round(np.corrcoef(LP), 4).tolist(), flush=True)
lp = np.log(P.mean(0) + 1e-12); assert len(lp) == 529390 and np.isfinite(lp).all()
np.save(f"{_FMR}/data/fm_f24_ev_lp.npy", lp.astype(np.float32))
zev = (lp - lp.mean()) / lp.std(); np.save(f"{_FMR}/data/fm_f24_ev.npy", zev.astype(np.float32))
# sanity vs val
Pv = np.stack([np.load(f"{_FMR}/data/fm_d7_bayes_pred_{r}_va.npy").astype(np.float64) for r in ("K96_ks0.7_s0", "K96_ks0.5_s2", "K192_ks0.7_s1")])
lpv = np.log(Pv.mean(0) + 1e-12)
q = np.linspace(0.005, 0.995, 199)
qe, qv = np.quantile(lp, q), np.quantile(lpv, q)
print(f"raw log p: eval mean {lp.mean():.4f} sd {lp.std():.4f} | val mean {lpv.mean():.4f} sd {lpv.std():.4f} | sd ratio ev/va {lp.std() / lpv.std():.4f}")
print(f"quantiles (1,10,50,90,99%) eval {np.round(np.quantile(lp, [.01, .1, .5, .9, .99]), 3)} val {np.round(np.quantile(lpv, [.01, .1, .5, .9, .99]), 3)}")
print(f"QQ: Spearman(quantiles) {spearmanr(qe, qv)[0]:.5f}, Pearson {np.corrcoef(qe, qv)[0, 1]:.5f}; "
      f"std-column QQ max |diff| {np.abs(np.quantile(zev, q) - np.quantile((lpv - lpv.mean()) / lpv.std(), q)).max():.4f}")
pany = P.mean(0)[oe].reshape(-1, 10).sum(1); print(f"eval event P(any) mean {pany.mean():.4f}; val {Pv.mean(0).reshape(-1, 10).sum(1).mean():.4f}")
say("done; wrote data/fm_f24_ev.npy, data/fm_f24_ev_lp.npy")
