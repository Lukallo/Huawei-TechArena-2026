#!/usr/bin/env python3
"""box6: cold-user ACHIEVABLE-ceiling diagnostic (marla 17:27). f24-style user posterior predictive
(estimator copied from box/box3_r99_f24.py: exact 11-way MNL z = B u.v + c, vMF importance sampling,
predictive p_i = E_w[softmax_i(u)]) on a calibrated v6q twin, with the twin's TRUE beta/c and
  VKIND=hat  -> V = truth['Vhat'] (what f24 does today)
  VKIND=true -> V = truth['V']    (true generator item vectors)
Output: JSON with within-event pos-anchored AUC per pre-cut activity group (0/1-2/3-5/6+), plus the
pooled 0-2 and 0-5 rows. Rows = the twin's val events (first event per user in [C4, C4+DAY)).
usage: VKIND=hat|true TWIN=box/work/twin6q NT=8 OUT=box/work/cold_pp/hat_twin6q.json python box/box6_cold_pp.py
"""
import os, sys, json, time
import numpy as np
import torch
from scipy.stats import rankdata

t00 = time.time(); say = lambda *x: print(f"[{time.time() - t00:5.0f}s]", *x, flush=True)
torch.set_num_threads(int(os.environ.get("NT", 8)))
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000; d = 8
TWIN = os.environ["TWIN"]; VKIND = os.environ.get("VKIND", "hat"); OUT = os.environ["OUT"]
RUNS = [(96, 0.7, 0), (96, 0.5, 2), (192, 0.7, 1)]

T = np.load(f"{TWIN}/train.npz"); T = {k: T[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
tr = np.load(f"{TWIN}/truth.npz", allow_pickle=True)
Vt = np.load(f"{TWIN}/truth.npz", allow_pickle=True)["V"].astype(np.float32)
Vh = tr["Vhat"].astype(np.float32)
V = Vt if VKIND == "true" else Vh
V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
par = json.loads(str(tr["params"].item())) if tr["params"].shape == () else json.loads(str(tr["params"]))
B = float(par["beta"]); c = float(par["c0"])
say(f"{TWIN} {VKIND}: B {B:.4f} c {c:.4f} V {V.shape}")

o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < C4)
eu_all = T["e_user"][pe].astype(np.int64)
so = np.argsort(eu_all, kind="stable"); pe = pe[so]; eu_all = eu_all[so]
Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32))
eoff = np.searchsorted(eu_all, np.arange(NU + 1))
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); m = T["h_ts"] < T0
k = np.unique((hu[m] * NI + T["h_item"][m]) * (1 << 22) + (T["h_ts"][m] - T0 + 30 * DAY) // 60)
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
Sw = torch.zeros(NU, 8).index_add_(0, wu, torch.from_numpy(V)[wi])
say(f"events < C4 {len(pe)}, warm-up clicks {len(k)}")
clk = torch.zeros(NU, 8).index_add_(0, torch.from_numpy(eu_all), (Ye[:, :, None] * torch.from_numpy(V)[Ce]).sum(1)) + Sw
U = clk.numpy()
Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9); nod = np.linalg.norm(U, axis=1) < 1e-6

# scoring rows: twin val events (first event per user in [C4, C4+DAY)) and their activity groups
sys.path.insert(0, "box"); from mg_c4_twin3_common import first_events
VE = first_events(T["e_user"].astype(np.int64), T["e_ts"].astype(np.int64), C4, C4 + DAY)
tu = T["e_user"][VE].astype(np.int64); ti = cand[VE].ravel().astype(np.int64); y2d = yev[VE]
npre = np.bincount(T["e_user"][T["e_ts"] < C4].astype(np.int64), minlength=NU)
grp = np.digitize(npre[tu], [1, 3, 6])
Vt_t = torch.from_numpy(V); Vv = Vt_t[torch.from_numpy(ti.reshape(-1, 10))]; Ev = len(VE)
say(f"val events {Ev}; groups {np.bincount(grp, minlength=4)}")

preds = []
for K, KS, SEED in RUNS:
    rng = np.random.default_rng(SEED)
    mu_np = Un.copy(); mu_np[nod] = rng.standard_normal((nod.sum(), 8)); mu_np /= np.linalg.norm(mu_np, axis=1, keepdims=True)
    mu = torch.from_numpy(mu_np.astype(np.float32))
    z = B * torch.einsum("ed,ekd->ek", mu[torch.from_numpy(eu_all)], Vt_t[Ce])
    lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), c)], 1), 1)
    p = torch.exp(z - lse[:, None]); Vc = Vt_t[Ce]
    g = B * torch.zeros(NU, 8).index_add_(0, torch.from_numpy(eu_all), ((Ye - p)[:, :, None] * Vc).sum(1)) + B * Sw
    mvec = (p[:, :, None] * Vc).sum(1)
    trH = B ** 2 * torch.zeros(NU).index_add_(0, torch.from_numpy(eu_all), (p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1))
    kap = np.clip(((g * mu).sum(1) + trH * (7 / 8) / 7).numpy(), 0.5, None) * KS
    del z, lse, p, Vc, mvec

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

    Us = np.zeros((NU, K, 8), np.float32); Wl = np.zeros((NU, K), np.float32); ess = np.zeros(NU)
    for a in range(0, NU, 3000):
        b_ = min(NU, a + 3000)
        S = torch.from_numpy(vmf(mu_np[a:b_], kap[a:b_], K)); e0, e1 = eoff[a], eoff[b_]
        lu = torch.from_numpy(eu_all[e0:e1] - a)
        zz = B * torch.einsum("ekd,eid->eki", S[lu], Vt_t[Ce[e0:e1]])
        l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
        lle = (Ye[e0:e1][:, None, :] * zz).sum(2) - l
        ll = torch.zeros(b_ - a, K).index_add_(0, lu, lle) + B * torch.einsum("nkd,nd->nk", S, Sw[a:b_])
        lq = torch.from_numpy(kap[a:b_].astype(np.float32))[:, None] * torch.einsum("nkd,nd->nk", S, mu[a:b_])
        lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
        Us[a:b_] = S.numpy(); Wl[a:b_] = w.numpy(); ess[a:b_] = (1 / (w ** 2).sum(1)).numpy()
    pred = np.zeros((Ev, 10))
    for a in range(0, Ev, 4000):
        b_ = min(Ev, a + 4000); uu = torch.from_numpy(tu[a:b_])
        S = torch.from_numpy(Us[uu.numpy()]); w = torch.from_numpy(Wl[uu.numpy()])
        zz = B * torch.einsum("nkd,nid->nki", S, Vv[a:b_])
        l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
        pred[a:b_] = (w[:, :, None] * torch.exp(zz - l[:, :, None])).sum(1).numpy()
    preds.append(pred.ravel()); del Us, Wl
    say(f"run K{K} ks{KS} s{SEED}: ESS median {np.median(ess):.1f}")

P = np.mean(preds, 0); sc = np.log(P + 1e-12); sc = (sc - sc.mean()) / (sc.std() + 1e-12)


def wau(score, y2d, grp):
    s2 = score.reshape(-1, 10); rk = rankdata(s2, axis=1)
    c_ = y2d.sum(1).astype(np.float64); n_ = 10.0 - c_
    num = (rk * y2d).sum(1) - c_ * (c_ + 1) / 2.0; den = c_ * n_
    mm = (c_ > 0) & (n_ > 0); out = {}
    for g_ in range(4):
        sel = mm & (grp == g_); out[g_] = float(num[sel].sum() / den[sel].sum())
    for key, gs in (("g02", (0, 1)), ("g05", (0, 1, 2))):
        sel = mm & np.isin(grp, gs); out[key] = float(num[sel].sum() / den[sel].sum())
    return out


res = wau(sc, y2d, grp)
res.update(twin=TWIN, vkind=VKIND, B=B, c=c, n_val_events=int(Ev),
           groups={str(g): int((grp == g).sum()) for g in range(4)},
           auc_global=float((0.0)))
from sklearn.metrics import roc_auc_score as _AUC
res["auc_global"]=float(_AUC(y2d.ravel(), sc.ravel()))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
say("RESULT " + json.dumps(res))
say("COLD_PP_DONE")
