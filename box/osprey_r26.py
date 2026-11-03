#!/usr/bin/env python3
"""osprey (box6) R26: user-side twin-trained equivariant mixer (R18's idea for USERS).
Per user, evidence vectors in the item frame Vf (R18 items): mean of clicked items (all / warm-up / in-window), mean of skipped items in
clicked events and in no-click events, exposure profile (mean of all shown items). u_new = unit(sum_k alpha_k(invariants) g_k),
invariants = log counts, log hours since last click, norms, pairwise cos. Target on the twin = true U rotated into Vf's frame by the
item Procrustes rotation. Eval = a minimal copy of magpie's R6 harness form (a) with any user matrix: held-out 11-way NLL (2-fold
scalar fit beta, gamma, c0, c1) and within AUC on first events per user in [C4, C7).
  STEP=feat  DATA_DIR=<train/eval dir> VF=<items npy> CUT=<unix> [TWIN_EVAL_HIST 1|0] OUT=<npz>
  STEP=train FEAT=<twin npz> TRUTH=<truth.npz> VHAT=<twin items used for the item Procrustes> OUT=<model.pt>
  STEP=apply FEAT=<real npz> MODEL=<pt> OUT=<U npy>
  STEP=eval  DATA_DIR=data VF=<items> [UFILE=<U npy>]   (no UFILE = form (a): unit mean of clicked items)
"""
import os
import sys
import time

import numpy as np

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
T0, C4, DAY, NU, NI = 1737331200, 1737676800, 86400, 54456, 50000
STEP = os.environ["STEP"]
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)
VIEWS = ["clk", "clk_warm", "clk_win", "skc", "skn", "expo"]


def click_log(T, E, CUT, with_eval):
    r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
    e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
    pre = (e_ts < CUT)[r_ev]
    hu = np.repeat(e_user, np.diff(h_off)); hi = h_item; ht = h_ts
    if with_eval and len(E["e_ts"]) > 1:
        hu = np.r_[hu, np.repeat(E["e_user"], np.diff(E["h_off"]))]; hi = np.r_[hi, E["h_item"]]; ht = np.r_[ht, E["h_ts"]]
    hk = ht < CUT; ck = pre & (r_click == 1)
    cu = np.r_[hu[hk], r_user[ck]].astype(np.int64); ci = np.r_[hi[hk], r_item[ck]].astype(np.int64); ct = np.r_[ht[hk], e_ts[r_ev[ck]]]
    key = (cu * NI + ci) * 4096 + (ct // 600) % 4096; _, first = np.unique(key, return_index=True)
    return cu[first], ci[first], ct[first], pre


def features():
    D_ = os.environ["DATA_DIR"]; CUT = int(os.environ["CUT"]); T = np.load(f"{D_}/train.npz"); E = np.load(f"{D_}/eval.npz")
    cu, ci, ct, pre = click_log(T, E, CUT, int(os.environ.get("TWIN_EVAL_HIST", 1)))
    V = unit(np.load(os.environ["VF"]).astype(np.float64)); K = V.shape[1]
    def umean(us, items, w=None):
        S = np.zeros((NU, K)); np.add.at(S, us, V[items]); n = np.bincount(us, minlength=NU).astype(float)
        return S / np.maximum(n, 1)[:, None], n
    g_clk, n_clk = umean(cu, ci); wm = ct < T0
    g_cw, n_cw = umean(cu[wm], ci[wm]); g_ci, n_ci = umean(cu[~wm], ci[~wm])
    r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
    evc = np.zeros(len(T["e_ts"]), bool); np.logical_or.at(evc, r_ev[r_click == 1], True)
    sk = pre & (r_click == 0); c_ = evc[r_ev[sk]]
    g_skc, n_skc = umean(r_user[sk][c_], r_item[sk][c_]); g_skn, n_skn = umean(r_user[sk][~c_], r_item[sk][~c_])
    g_ex, n_ex = umean(r_user[pre], r_item[pre])
    last = np.full(NU, CUT - 30 * DAY, np.float64); np.maximum.at(last, cu, ct.astype(np.float64))
    G = np.stack([g_clk, g_cw, g_ci, g_skc, g_skn, g_ex], 1)
    counts = np.c_[n_clk, n_cw, n_ci, n_skc, n_skn, n_ex, (CUT - last) / 3600.0]
    np.savez(os.environ["OUT"], G=G.astype(np.float32), counts=counts.astype(np.float32))
    say(f"user features {G.shape}; users with clicks {(n_clk > 0).mean():.3f}, mean clicks {n_clk.mean():.1f}, warm share {n_cw.sum() / n_clk.sum():.3f}")


def invariants(G, c):
    import torch
    n = torch.linalg.norm(G, dim=-1); Gu = G / (n[..., None] + 1e-9); C = torch.einsum("nkd,njd->nkj", Gu, Gu)
    iu = torch.triu_indices(G.shape[1], G.shape[1], 1)
    return torch.cat([torch.log1p(c), n, C[:, iu[0], iu[1]]], 1)


def mixer(nin, nk):
    import torch
    net = torch.nn.Sequential(torch.nn.Linear(nin, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, nk))
    with torch.no_grad():
        net[-1].weight.zero_(); net[-1].bias.copy_(torch.tensor([1.0] + [0.0] * (nk - 1)))   # start = clicked-item mean = form (a)
    return net


def fwd(net, G, s):
    import torch
    return torch.nn.functional.normalize((net(s)[..., None] * G).sum(1), dim=-1)


def train():
    import torch
    torch.manual_seed(0); torch.set_num_threads(int(os.environ.get("NT", 24)))
    z = np.load(os.environ["FEAT"]); G = torch.tensor(z["G"]); c = torch.tensor(z["counts"])
    tr = np.load(os.environ["TRUTH"]); Vt = unit(tr["V"].astype(np.float64)); Vh = unit(np.load(os.environ["VHAT"]).astype(np.float64))
    U_, _, Wt = np.linalg.svd(Vt.T @ Vh); Rm = U_ @ Wt
    Y = torch.tensor(unit(unit(tr["U"].astype(np.float64)) @ Rm), dtype=torch.float32)
    ok = c[:, 0] > 0; G, c, Y = G[ok], c[ok], Y[ok]
    s = invariants(G, c); mu, sd = s.mean(0), s.std(0) + 1e-6; s = (s - mu) / sd
    base = (torch.nn.functional.normalize(G[:, 0], dim=-1) * Y).sum(1)
    fold = torch.tensor(np.random.default_rng(0).integers(0, 5, len(G))); oof = torch.zeros(len(G))
    for f in range(5):
        net = mixer(s.shape[1], G.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5); m = fold != f
        for _ in range(300):
            opt.zero_grad(); (1 - (fwd(net, G[m], s[m]) * Y[m]).sum(1)).mean().backward(); opt.step()
        with torch.no_grad():
            oof[~m] = (fwd(net, G[~m], s[~m]) * Y[~m]).sum(1)
    nc = c[:, 0].numpy()
    for lo, hi in ((1, 5), (5, 10), (10, 20), (20, 1e9)):
        mk = (nc >= lo) & (nc < hi)
        say(f"   users with {lo}-{hi if hi < 1e9 else 'inf'} clicks ({mk.mean():.3f}): cos form-a {base[mk].mean():.4f} -> CV {oof[mk].mean():.4f}")
    say(f"twin CV cos to true u: form (a) {base.mean():.4f} -> mixer {oof.mean():.4f} (d {oof.mean() - base.mean():+.4f})")
    net = mixer(s.shape[1], G.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)
    for _ in range(300):
        opt.zero_grad(); (1 - (fwd(net, G, s) * Y).sum(1)).mean().backward(); opt.step()
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, nin=s.shape[1], nk=G.shape[1]), os.environ["OUT"])
    with torch.no_grad():
        a = net(s).mean(0)
    say(f"saved; mean weights {dict(zip(VIEWS, np.round(a.numpy(), 3)))}")


def apply():
    import torch
    z = np.load(os.environ["FEAT"]); G = torch.tensor(z["G"]); c = torch.tensor(z["counts"]); M = torch.load(os.environ["MODEL"])
    net = mixer(M["nin"], M["nk"]); net.load_state_dict(M["state"]); s = (invariants(G, c) - M["mu"]) / M["sd"]
    with torch.no_grad():
        U = fwd(net, G, s).numpy()
    nz = z["counts"][:, 0] == 0; U[nz] = 0.0                                      # no clicks: no taste (as form a)
    np.save(os.environ["OUT"], U.astype(np.float32)); say(f"U {U.shape}; cos to form (a) {(U[~nz] * unit(z['G'][~nz, 0])).sum(1).mean():.4f}")


def evaluate():
    from scipy.optimize import minimize
    sys.path.insert(0, os.environ.get("MG_TOOLS", "../box6_jobs/r6/tools/loop")); from mg_c4_twin3_common import first_events, rep_flags
    T = np.load("data/train.npz"); E = np.load("data/eval.npz"); o = np.argsort(T["r_ev"], kind="stable")
    C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
    eu = T["e_user"].astype(np.int64); ets = T["e_ts"].astype(np.int64); hoff = T["h_off"]; hitem = T["h_item"].astype(np.int64)
    REP, _ = rep_flags(C, hoff, hitem)
    cu, ci, ct, pre_r = click_log(T, E, C4, 1)
    V = unit(np.load(os.environ["VF"]).astype(np.float64))
    nclk = np.bincount(cu, minlength=NU)
    if os.environ.get("UFILE"):
        U = np.load(os.environ["UFILE"]).astype(np.float64)
    else:
        S = np.zeros((NU, V.shape[1])); np.add.at(S, cu, V[ci]); U = unit(S)
    pre = np.flatnonzero(ets < C4); nev = np.bincount(eu[pre], minlength=NU).astype(float); nhc = np.bincount(eu[pre], weights=Y[pre].any(1), minlength=NU)
    r0 = nhc.sum() / nev.sum(); rate = (nhc + 5 * r0) / (nev + 5); chat = np.log(rate / (1 - rate))
    Ev = first_events(eu, ets, C4, T0 + 7 * DAY); Ev = Ev[nclk[eu[Ev]] > 0]
    Ue = eu[Ev]; Ce = C[Ev]; Ye = Y[Ev]; Re = REP[Ev].astype(float); has = Ye.any(1); single = Ye.sum(1) == 1; nE = len(Ev)
    F = np.einsum("nkd,nd->nk", V[Ce], U[Ue]); X = np.stack([F, Re], 2); Xo = np.c_[np.ones(nE), chat[Ue]]; yo = (~has).astype(float)
    if os.environ.get("BFILE"):   # osprey R80: + an item-intercept term (fitted coefficient); BFILE=lc uses log1p(item clicks < C4)
        bf = os.environ["BFILE"]
        bv = np.log1p(np.bincount(ci, minlength=NI)).astype(float) if bf == "lc" else np.load(bf).astype(float).ravel()
        X = np.concatenate([X, bv[Ce][..., None]], 2)
    fold = np.arange(nE) % 2
    def nll(th, idx, per=False):
        k_ = X.shape[2]; z = X[idx] @ th[:k_]; z0 = Xo[idx] @ th[k_:]; m = np.maximum(z.max(1), z0)
        ll = (z * Ye[idx]).sum(1) + z0 * yo[idx] - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))
        return -ll if per else -ll.mean()
    out = np.zeros(nE)
    for f in (0, 1):
        trn, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        th = minimize(nll, np.r_[1.0, 1.0, [0.0] * (X.shape[2] - 2), 0.5, 1.0], args=(trn,), method="L-BFGS-B").x; out[te] = nll(th, te, True)
    s_, y_ = F[single], Ye[single]; sp_ = s_[y_][:, None]
    w = float((((s_ < sp_) & ~y_).sum(1) + 0.5 * ((s_ == sp_) & ~y_).sum(1)).mean() / 9)
    tag = os.environ.get("UFILE", "form (a) mean dir") + (" + b:" + os.path.basename(os.environ["BFILE"]) if os.environ.get("BFILE") else "")
    say(f"eval events {nE:,}: NLL {out.mean():.5f}  within {w:.5f}  [{os.path.basename(tag)}]")
    np.save(os.environ.get("NLL_OUT", "/dev/null") if os.environ.get("NLL_OUT") else os.devnull, out) if os.environ.get("NLL_OUT") else None


{"feat": features, "train": train, "apply": apply, "eval": evaluate}[STEP]()
