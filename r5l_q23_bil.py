#!/usr/bin/env python3
"""Q16: pooled low-rank learned choice metric e_u^T (L R^T) f_i, on the Q11 exposure basis, for the VAL_DAY=4 rows.

Per cutoff d in {1,2,3}: target = each user's first event in [c_d, c_d + 1 day); e_u, f_i = the Q11 definition at c_d
(r5l_q23_common.expo_state: base impressions < c_d + own slate), dims 1..23, rotated into the c4 basis by weighted
orthogonal Procrustes on the item factors. Taste = Rocchio cosine on the ft k14 sphere at c_d (as r5b_bilin.py); rep =
candidate in the event's visible history. 11-way softmax (no-click option with a per-day constant), exposure term in
the 10 candidate logits only:  z_k = b_t taste_k + b_r rep_k + e_u^T A f_k.
  1. rank choice: fit on days 1-2, score day-3 within AUC, r in {4, 8, 12} and full A (23x23), plus taste-only.
  BASIS=global TAG=_glob: one basis (c4's item factors) for every day instead of per-cutoff bases + Procrustes
  (Procrustes cos to c4 is only 0.35/0.54 for days 1/2). Item factors then see impressions after c_d (label-free;
  only A's fit sees them, never the val features).
  2. final: fit on days 1-3 (val labels never seen), score the val rows -> data/r5l_q23_bil_va.npz (bilA_r*, + dmax).
"""
import os
import time

import numpy as np
import torch

from r5l_q23_common import DAY, F32, NI, NU, T0, expo_state, first_events, procrustes, unit

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
torch.manual_seed(0); torch.set_num_threads(int(os.environ.get("N_THREADS", 4)))
T = dict(np.load("data/train.npz")); E = {k: np.load("data/eval.npz")[k] for k in ("e_user", "e_ts", "h_off", "h_item", "h_ts")}
r_ts = T["e_ts"][T["r_ev"]]
o2 = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o2].reshape(-1, 10).astype(np.int64)
yev = T["r_click"][o2].reshape(-1, 10); del o2
eu_ = T["e_user"].astype(np.int64); ets = T["e_ts"]; nE = len(ets); hoff = T["h_off"]
tgt_all = np.where(yev.max(1) > 0, yev.argmax(1), 10)
h_ev = np.repeat(np.arange(nE), np.diff(hoff))
hu = np.r_[eu_[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); hts = np.r_[T["h_ts"], E["h_ts"]]; del h_ev
C4 = T0 + 4 * DAY
R = np.load("data/pt2tsf20_Rva.npy"); vev = T["r_ev"][R].reshape(-1, 10)[:, 0]
assert (cand[vev].ravel() == T["r_item"][R]).all()


def rep_of(evs):
    out = np.zeros((len(evs), 10), F32)
    for j, e in enumerate(evs):
        h = T["h_item"][hoff[e]:hoff[e + 1]]
        if len(h):
            out[j] = np.isin(cand[e], h)
    return out


def taste(c, evs):
    Vf = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0)
    V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(F32)
    mm = hts < c; ck = np.unique(hu[mm].astype(np.int64) * NI + hi[mm])
    Q = np.zeros((NU, 8)); np.add.at(Q, ck // NI, V[ck % NI])
    pre = np.flatnonzero(ets < c); sk = yev[pre] == 0
    Qb = np.zeros((NU, 8)); np.add.at(Qb, np.repeat(eu_[pre], 10).reshape(-1, 10)[sk], V[cand[pre][sk]])
    ncl = np.bincount(ck // NI, minlength=NU)[:, None]
    nsk = np.bincount(np.repeat(eu_[pre], 10).reshape(-1, 10)[sk], minlength=NU)[:, None]
    U = (Q / np.maximum(ncl, 1) - 0.8 * (nsk / (nsk + 50)) * Qb / np.maximum(nsk, 1)).astype(F32)
    return np.einsum("bd,bkd->bk", U[eu_[evs]], V[cand[evs]])


S4 = expo_state(T, r_ts, C4, eu_[np.repeat(vev, 10)], cand[vev].ravel())
F4, n4 = S4["Fi"], S4["ni"]
BASIS = os.environ.get("BASIS", "percut"); TAG = os.environ.get("TAG", "")
D = {}
D["val"] = dict(e=S4["eu"].reshape(-1, 10, 24)[:, 0, 1:], f=F4[cand[vev]][..., 1:])
del S4
for d in (1, 2, 3):
    c = T0 + d * DAY
    evs = first_events(eu_, ets, c, c + DAY)
    if BASIS == "global":   # one basis (c4's) for every day; e_u as of c_d (impressions < c_d + own slate)
        mb = r_ts < c; bu = T["r_user"][mb].astype(np.int64); bi = T["r_item"][mb]
        Pb = np.zeros((NU, 24), F32); np.add.at(Pb, bu, F4[bi]); nb = np.bincount(bu, minlength=NU)
        ee = (Pb[eu_[evs]] + F4[cand[evs]].sum(1)) / (nb[eu_[evs]] + 10)[:, None]
        D[d] = dict(e=ee[:, 1:], f=F4[cand[evs]][..., 1:], tas=taste(c, evs), rep=rep_of(evs), tgt=tgt_all[evs])
        say(f"day {d}: {len(evs):,} first events (global c4 basis)"); del Pb, bu, bi, mb
        continue
    S = expo_state(T, r_ts, c, eu_[np.repeat(evs, 10)], cand[evs].ravel())
    w = np.sqrt(np.minimum(S["ni"], n4)).astype(np.float64)
    Qr = procrustes(S["Fi"], F4, w)
    Fa = S["Fi"][:, 1:] @ Qr
    fit_q = np.average((unit(Fa) * F4[:, 1:]).sum(1), weights=w)
    D[d] = dict(e=S["eu"].reshape(-1, 10, 24)[:, 0, 1:] @ Qr, f=Fa[cand[evs]], tas=taste(c, evs), rep=rep_of(evs),
                tgt=tgt_all[evs])
    say(f"day {d}: {len(evs):,} first events, clicked {np.mean(D[d]['tgt'] < 10):.3f}; Procrustes weighted cos to c4 "
        f"basis {fit_q:.3f}")
    del S
TT = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)


def fit(days, rank, bil=True, lam=1e-4):
    ts_ = [{k: TT(v) if k != "tgt" else torch.as_tensor(v) for k, v in D[d].items()} for d in days]
    p = {"bt": torch.tensor(5.0, requires_grad=True), "br": torch.tensor(0.5, requires_grad=True),
         "c0": torch.full((len(days),), 3.0, requires_grad=True)}
    if bil and rank == "full":
        p["A"] = torch.zeros(23, 23, requires_grad=True)
    elif bil:
        g = torch.Generator().manual_seed(0)
        p["L"] = (0.05 * torch.randn(23, rank, generator=g)).requires_grad_()
        p["R"] = (0.05 * torch.randn(23, rank, generator=g)).requires_grad_()
    ntot = sum(len(t["tgt"]) for t in ts_)

    def A_():
        return p["A"] if "A" in p else p["L"] @ p["R"].T

    def loss():
        l = 0.0
        for j, t in enumerate(ts_):
            z = p["bt"] * t["tas"] + p["br"] * t["rep"]
            if bil:
                z = z + torch.einsum("bd,de,bke->bk", t["e"], A_(), t["f"])
            z = torch.cat([z, p["c0"][j].expand(len(z), 1)], 1)
            l = l + torch.nn.functional.cross_entropy(z, t["tgt"], reduction="sum")
        reg = 0.0
        if bil:
            reg = lam * ((p["A"] ** 2).sum() if "A" in p else (p["L"] ** 2).sum() + (p["R"] ** 2).sum())
        return l / ntot + reg

    opt = torch.optim.LBFGS(list(p.values()), lr=0.5, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); l = loss(); l.backward(); return l
    for _ in range(4):
        opt.step(closure)
    return p, (A_().detach().numpy() if bil else None)


def within(S, tgt):
    hv = tgt < 10; s = S[hv]; sc = s[np.arange(len(s)), tgt[hv]][:, None]
    return float((((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9).mean())


def score(p, A, dd):
    z = float(p["bt"]) * dd["tas"] + float(p["br"]) * dd["rep"]
    if A is not None:
        z = z + np.einsum("bd,de,bke->bk", dd["e"], A, dd["f"])
    return z


ranks = [4, 8, 12, "full"]
say("rank choice: fit days 1-2, score day 3 (within-event AUC, clicked events)")
p0, _ = fit((1, 2), None, bil=False); b3 = within(score(p0, None, D[3]), D[3]["tgt"])
print(f"  taste+rep only: day-3 within {b3:.5f}  bt {float(p0['bt']):.2f} br {float(p0['br']):.2f}", flush=True)
for r in ranks:
    p, A = fit((1, 2), r)
    w3 = within(score(p, A, D[3]), D[3]["tgt"])
    sv = np.linalg.svd(A, compute_uv=False)
    print(f"  r={r}: day-3 within {w3:.5f} ({w3 - b3:+.5f})  bil-only within "
          f"{within(np.einsum('bd,de,bke->bk', D[3]['e'], A, D[3]['f']), D[3]['tgt']):.5f}  sv {np.round(sv[:6], 2).tolist()}",
          flush=True)
say("final fits on days 1-3 -> val columns")
out = {}
for r in ranks:
    p, A = fit((1, 2, 3), r)
    v = np.einsum("bd,de,bke->bk", D["val"]["e"], A, D["val"]["f"])
    nm = f"bilA_r{r}"
    out[nm] = v.ravel().astype(F32); out[nm + "_dmax"] = (v - v.max(1, keepdims=True)).ravel().astype(F32)
    out[nm + "_rk"] = v.argsort(1).argsort(1).ravel().astype(F32)
    np.save(f"data/r5l_q23_A{TAG}_{r}.npy", A)
    print(f"  r={r}: A diag {np.round(np.diag(A)[:10], 2).tolist()}  |offdiag|/|A| "
          f"{np.linalg.norm(A - np.diag(np.diag(A))) / np.linalg.norm(A):.2f}", flush=True)
y = np.load("data/pt2tsf20_yva.npy").reshape(-1, 10); tv = np.where(y.max(1) > 0, y.argmax(1), 10)
for k in out:
    if not k.endswith(("_dmax", "_rk")):
        print(f"  val standalone within {k}: {within(out[k].reshape(-1, 10), tv):.5f}")
np.savez(f"data/r5l_q23_bil_va{TAG}.npz", **out)
say(f"wrote data/r5l_q23_bil_va{TAG}.npz")
