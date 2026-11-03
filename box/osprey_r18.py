#!/usr/bin/env python3
"""osprey (box6) R18: amortised item estimator, trained on the twin (truth known), applied to real data.

Frame problem: an estimated item set Vhat lives in an arbitrary rotation of the 8-sphere, different on twin and real, so a net on raw
coordinates would not transfer. The model is therefore ROTATION-EQUIVARIANT: per item i,
    v_new_i = unit( sum_k alpha_k(s_i) * f_ik )
with evidence vectors f_ik (all in Vhat's frame): Vhat_i, mean clicker profile, mean skipper profile in clicked events, mean skipper
profile in no-click events, mean warm-up clicker profile (profile of user w = unit mean of Vhat over w's clicks before the cutoff,
leave-one-out of item i), and invariant inputs s_i: log counts, |f_ik|, all pairwise cos(f_ij, f_ik). alpha = small MLP(s).
Training (twin): target = truth V rotated into Vhat's frame by orthogonal Procrustes; loss = 1 - cos; 5-fold item-held-out CV.
  STEP=feat DATA_DIR=<dir with train.npz/eval.npz> VHAT=<npy> CUT=<unix> OUT=<npz> [TWIN_EVAL_HIST=0]
  STEP=train FEAT=<twin feat npz> TRUTH=<truth.npz> OUT=<model.pt>      (prints CV cos vs Vhat's)
  STEP=apply FEAT=<real feat npz> MODEL=<model.pt> OUT=<V_r18.npy>
"""
import os
import time

import numpy as np

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
T0 = 1737331200; NU, NI = 54456, 50000
STEP = os.environ["STEP"]
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)
NAMES = ["vhat", "clk", "skc", "skn", "warm"]


def features():
    D_ = os.environ["DATA_DIR"]; CUT = int(os.environ["CUT"])
    T = np.load(f"{D_}/train.npz"); E = np.load(f"{D_}/eval.npz")
    r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
    e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
    pre = (e_ts < CUT)[r_ev]
    hu = np.repeat(e_user, np.diff(h_off)); hi = h_item; ht = h_ts
    if int(os.environ.get("TWIN_EVAL_HIST", 1)) and len(E["e_ts"]) > 1:
        hu = np.r_[hu, np.repeat(E["e_user"], np.diff(E["h_off"]))]; hi = np.r_[hi, E["h_item"]]; ht = np.r_[ht, E["h_ts"]]
    hk = ht < CUT; ck = pre & (r_click == 1)
    cu = np.r_[hu[hk], r_user[ck]].astype(np.int64); ci = np.r_[hi[hk], r_item[ck]].astype(np.int64); ct = np.r_[ht[hk], e_ts[r_ev[ck]]]
    key = (cu * NI + ci) * 4096 + (ct // 600) % 4096; _, first = np.unique(key, return_index=True)
    cu, ci, ct = cu[first], ci[first], ct[first]
    V = unit(np.load(os.environ["VHAT"]).astype(np.float64)); K = V.shape[1]
    P = np.zeros((NU, K)); np.add.at(P, cu, V[ci]); ncu = np.bincount(cu, minlength=NU).astype(float)
    # leave-one-out clicker profile for (w, i): unit(P_w - V_i)
    loo = unit(P[cu] - V[ci])
    def item_mean(us, items, prof):
        S = np.zeros((NI, K)); np.add.at(S, items, prof); n = np.bincount(items, minlength=NI).astype(float)
        return S / np.maximum(n, 1)[:, None], n
    F_clk, n_clk = item_mean(cu, ci, loo)
    warm = ct < T0; F_warm, n_warm = item_mean(cu[warm], ci[warm], loo[warm])
    Pu = unit(P)
    ev_click = np.zeros(len(e_ts), bool); np.logical_or.at(ev_click, r_ev[r_click == 1], True)
    sk = pre & (r_click == 0); clk_ev = ev_click[r_ev[sk]]
    su, si = r_user[sk], r_item[sk]
    F_skc, n_skc = item_mean(su[clk_ev], si[clk_ev], Pu[su[clk_ev]])
    F_skn, n_skn = item_mean(su[~clk_ev], si[~clk_ev], Pu[su[~clk_ev]])
    Fv = np.stack([V, F_clk, F_skc, F_skn, F_warm], 1)               # (NI, 5, K)
    counts = np.c_[n_clk, n_skc, n_skn, n_warm]
    np.savez(os.environ["OUT"], F=Fv.astype(np.float32), counts=counts.astype(np.float32), names=np.array(NAMES))
    say(f"features {Fv.shape}; items with clicks {(n_clk > 0).mean():.3f}; mean clicks {n_clk.mean():.1f}, skips c/nc {n_skc.mean():.1f}/{n_skn.mean():.1f}")


def invariants(F, counts):
    import torch
    n = torch.linalg.norm(F, dim=-1)                                # (N, 5)
    Fu = F / (n[..., None] + 1e-9); G = torch.einsum("nkd,njd->nkj", Fu, Fu)
    iu = torch.triu_indices(F.shape[1], F.shape[1], 1)
    return torch.cat([torch.log1p(counts), n, G[:, iu[0], iu[1]]], 1)


class Mixer:
    def __init__(self, nin, nk):
        import torch
        self.net = torch.nn.Sequential(torch.nn.Linear(nin, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, nk))
        with torch.no_grad():
            self.net[-1].weight.zero_(); self.net[-1].bias.copy_(torch.tensor([1.0] + [0.0] * (nk - 1)))   # start = Vhat

    def __call__(self, F, s):
        import torch
        a = self.net(s); return torch.nn.functional.normalize((a[..., None] * F).sum(1), dim=-1)


def train():
    import torch
    torch.manual_seed(0); torch.set_num_threads(int(os.environ.get("NT", 16)))
    feats = os.environ["FEAT"].split(","); truths = os.environ["TRUTH"].split(",")
    truths = truths * len(feats) if len(truths) == 1 else truths
    Fs, cs, Ys = [], [], []
    for fp, tp in zip(feats, truths):                                  # several twin seeds pooled; each in its own Vhat frame
        z = np.load(fp); tr = np.load(tp); Vt = unit(tr["V"].astype(np.float64)); Vh = unit(z["F"][:, 0].astype(np.float64))
        U_, _, Wt = np.linalg.svd(Vt.T @ Vh); Rm = U_ @ Wt                # Procrustes: Vt @ Rm ~ Vh
        Fs.append(z["F"]); cs.append(z["counts"]); Ys.append(unit(Vt @ Rm))
    F = torch.tensor(np.concatenate(Fs)); c = torch.tensor(np.concatenate(cs)); Y = torch.tensor(np.concatenate(Ys), dtype=torch.float32)
    say(f"pooled {len(feats)} twin feature set(s): {len(F):,} item rows")
    s = invariants(F, c); mu, sd = s.mean(0), s.std(0) + 1e-6; s = (s - mu) / sd
    base = (torch.nn.functional.normalize(F[:, 0], dim=-1) * Y).sum(1)
    say(f"twin: Procrustes-aligned truth; cos(Vhat, truth) mean {base.mean():.4f}; invariants {s.shape[1]}")
    fold = torch.tensor(np.tile(np.random.default_rng(0).integers(0, 5, NI), len(F) // NI))   # same item held out in every seed
    oof = torch.zeros(len(F)); models = []
    for f in range(5):
        m = Mixer(s.shape[1], F.shape[1]); opt = torch.optim.Adam(m.net.parameters(), lr=3e-3, weight_decay=1e-5)
        trm = fold != f
        for ep in range(300):
            opt.zero_grad(); loss = (1 - (m(F[trm], s[trm]) * Y[trm]).sum(1)).mean(); loss.backward(); opt.step()
        with torch.no_grad():
            oof[~trm] = (m(F[~trm], s[~trm]) * Y[~trm]).sum(1)
        models.append(m)
    nck = c[:, 0].numpy()
    for lo, hi in ((0, 1), (1, 6), (6, 21), (21, 1e9)):
        mk = (nck >= lo) & (nck < hi)
        say(f"   items with {lo}-{hi if hi < 1e9 else 'inf'} clicks ({mk.mean():.3f}): cos Vhat {base[mk].mean():.4f} -> CV {oof[mk].mean():.4f}")
    say(f"CV cos to truth: Vhat {base.mean():.4f} -> mixer {oof.mean():.4f} (d {oof.mean() - base.mean():+.4f})")
    m = Mixer(s.shape[1], F.shape[1]); opt = torch.optim.Adam(m.net.parameters(), lr=3e-3, weight_decay=1e-5)
    for ep in range(300):
        opt.zero_grad(); loss = (1 - (m(F, s) * Y).sum(1)).mean(); loss.backward(); opt.step()
    torch.save(dict(state=m.net.state_dict(), mu=mu, sd=sd, nin=s.shape[1], nk=F.shape[1]), os.environ["OUT"])
    with torch.no_grad():
        a = m.net(s).mean(0)
    say(f"saved {os.environ['OUT']}; mean mixing weights {dict(zip(NAMES, np.round(a.numpy(), 3)))}")


def apply():
    import torch
    z = np.load(os.environ["FEAT"]); F = torch.tensor(z["F"]); c = torch.tensor(z["counts"]); M = torch.load(os.environ["MODEL"])
    m = Mixer(M["nin"], M["nk"]); m.net.load_state_dict(M["state"])
    s = (invariants(F, c) - M["mu"]) / M["sd"]
    with torch.no_grad():
        Vn = m(F, s).numpy()
    # guard: items with NO clicks before the cutoff have a zero clicker-mean input, a case the twin never shows (its items all have
    # clicks), and the mixer can flip them on skipper evidence alone; keep Vhat for them
    nz = z["counts"][:, 0] == 0; Vn[nz] = unit(z["F"][nz, 0])
    np.save(os.environ["OUT"], Vn.astype(np.float32)); say(f"guard: {int(nz.sum())} zero-click items kept at Vhat")
    say(f"V_r18 {Vn.shape}; mean cos to Vhat {(Vn * unit(z['F'][:, 0])).sum(1).mean():.4f}")


{"feat": features, "train": train, "apply": apply}[STEP]()
