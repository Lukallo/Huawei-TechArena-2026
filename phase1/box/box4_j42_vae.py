#!/usr/bin/env python3
"""box4 J42 screen: Mult-VAE with skips as explicit negatives (+ warm-up clicks), fitted at one cutoff on pre-cutoff data only.

Data before the cutoff c (leak rule): click bags = logged clicks (train events e_ts < c) + history entries h_ts < c (warm-up
clicks included), counted per (user, item); skips = shown-not-clicked (user, item) pairs from events e_ts < c, minus any pair
the user clicked. Input x_u = log1p(clicks) - W_SKIP * log1p(skips), L2-normalised, dropout 0.5 (training only).
Model: 50k -> 600 (tanh) -> mu/logvar 200 -> 600 (tanh) -> 50k logits. Loss per user: multinomial NLL of the click counts
+ LAM * logistic loss on the observed cells (click = 1, skip = 0; logit + global bias) + beta * KL (annealed 0 -> BETA).
Screen (scored rows = the r6_rg pool val rows, users' first events after c = day 4): candidate score = decoder logit of the
user's pre-cutoff profile (mu, no dropout). Reports per checkpoint: within-event AUC on clicked events, global AUC, and the
within-event Spearman vs combo9 (box/work/combo9/combo9_va.npy, as box/pretest.py). Fixed epochs, every checkpoint reported.
Bars (J42): within >= 0.80 and rho <= 0.95. Saves the last checkpoint's scores in pool va_rowidx order.
  EPOCHS=20 W_SKIP=0.3 LAM=1 BETA=0.2 NT=48 python box/box4_j42_vae.py
"""
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

E = lambda k, d: type(d)(os.environ.get(k, d))
EPOCHS, W_SKIP, LAM, BETA, NT = E("EPOCHS", 20), E("W_SKIP", 0.3), E("LAM", 1.0), E("BETA", 0.2), E("NT", 48)
BATCH, H, Z, LR, CK = E("BATCH", 500), E("H", 600), E("Z", 200), E("LR", 1e-3), E("CK", 5)
OUT = E("OUT", "box/work/box4_j42/vae_va.npy")
torch.set_num_threads(NT); torch.manual_seed(0); rng = np.random.default_rng(0)
t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
T = np.load("data/train.npz"); NU, NI = 54456, 50000; c = 1737331200 + 4 * 86400
r_ev, r_user, r_item, r_click, e_ts = (T[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_ts"))
pre = e_ts[r_ev] < c
# clicks: logged clicks before c + history entries before c, deduplicated on (user, item, minute) then counted per (user, item)
ck = pre & (r_click == 1)
hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hm = T["h_ts"] < c
cu = np.r_[r_user[ck].astype(np.int64), hu[hm]]; ci = np.r_[r_item[ck].astype(np.int64), T["h_item"][hm].astype(np.int64)]
ct = np.r_[e_ts[r_ev[ck]], T["h_ts"][hm]] // 60
k3 = np.unique(np.stack([cu, ci, ct], 1), axis=0); cu, ci = k3[:, 0], k3[:, 1]
C = sp.csr_matrix((np.ones(len(cu), np.float32), (cu, ci)), shape=(NU, NI)); C.sum_duplicates()
sk = pre & (r_click == 0)
S = sp.csr_matrix((np.ones(int(sk.sum()), np.float32), (r_user[sk], r_item[sk])), shape=(NU, NI)); S.sum_duplicates()
S = S - S.multiply(C > 0); S.eliminate_zeros()
X = C.copy(); X.data = np.log1p(X.data); Xs = S.copy(); Xs.data = np.log1p(Xs.data); X = (X - W_SKIP * Xs).tocsr()
nrm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); X = (sp.diags(1 / np.maximum(nrm, 1e-9)) @ X).tocsr().astype(np.float32)
users = np.flatnonzero(np.asarray(C.sum(1)).ravel() > 0)
log(f"cutoff day 4: users with clicks {len(users):,}, click cells {C.nnz:,} (sum {C.sum():,.0f}), skip cells {S.nnz:,}; "
    f"W_SKIP {W_SKIP} LAM {LAM} BETA {BETA} EPOCHS {EPOCHS}")


class VAE(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.e1 = torch.nn.Linear(NI, H); s.mu = torch.nn.Linear(H, Z); s.lv = torch.nn.Linear(H, Z)
        s.d1 = torch.nn.Linear(Z, H); s.d2 = torch.nn.Linear(H, NI); s.b = torch.nn.Parameter(torch.zeros(1)); s.drop = torch.nn.Dropout(0.5)

    def forward(s, x, train=True):
        h = torch.tanh(s.e1(s.drop(x) if train else x)); mu, lv = s.mu(h), s.lv(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if train else mu
        return s.d2(torch.tanh(s.d1(z))), mu, lv


M = VAE(); opt = torch.optim.Adam(M.parameters(), lr=LR)
dense = lambda A, ix: torch.from_numpy(A[ix].toarray())

# scored rows: pool val rows, grouped by event
Zp = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Zp["va_rowidx"]; y = Zp["y_va"].astype(int)
ev = r_ev[vri]; assert (e_ts[ev] >= c).all()
base = np.load("box/work/combo9/combo9_va.npy").ravel(); assert len(base) == len(vri)
vu, vi = r_user[vri].astype(np.int64), r_item[vri].astype(np.int64)


@torch.no_grad()
def score():
    M.eval(); out = np.empty(len(vri), np.float32)
    uu, inv = np.unique(vu, return_inverse=True)                 # rows -> index of their user in uu
    for s in range(0, len(uu), 2000):
        lo, _, _ = M(dense(X, uu[s:s + 2000]), train=False)
        m = (inv >= s) & (inv < s + 2000)
        out[m] = lo[torch.from_numpy(inv[m] - s), torch.from_numpy(vi[m])].numpy()
    M.train(); return out


def report(tag, s):
    df = pd.DataFrame({"e": ev, "s": s, "y": y, "b": base}); g = df.groupby("e")
    rk = g["s"].rank(); cl = df["y"] == 1; nn = g["s"].transform("size")
    within = float(((rk[cl] - 1) / (nn[cl] - 1)).mean())
    ra, rb = rk, g["b"].rank(); ra = ra - ra.groupby(df["e"]).transform("mean"); rb = rb - rb.groupby(df["e"]).transform("mean")
    rho = float(((ra * rb).groupby(df["e"]).sum() / np.sqrt((ra**2).groupby(df["e"]).sum() * (rb**2).groupby(df["e"]).sum()).replace(0, np.nan)).mean())
    log(f"SCREEN {tag}: within {within:.4f}  global AUC {roc_auc_score(y, s):.5f}  rho vs combo9 {rho:.3f}  "
        f"[bars within >= 0.80, rho <= 0.95: {'PASS' if within >= 0.80 and rho <= 0.95 else 'FAIL'}]")


steps = 0; total = EPOCHS * int(np.ceil(len(users) / BATCH))
for ep in range(EPOCHS):
    perm = rng.permutation(users); tl = 0.0
    for s in range(0, len(perm), BATCH):
        ix = perm[s:s + BATCH]; x = dense(X, ix); cc = dense(C, ix); ss = dense(S, ix)
        logit, mu, lv = M(x)
        nll = -(torch.log_softmax(logit, 1) * cc).sum(1).mean()
        obs = (cc > 0) | (ss > 0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits((logit + M.b)[obs], (cc > 0)[obs].float(), reduction="sum") / len(ix)
        kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean(); beta = BETA * min(1.0, steps / (0.5 * total))
        loss = nll + LAM * bce + beta * kl
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1; tl += float(loss) * len(ix)
    log(f"epoch {ep + 1}/{EPOCHS}: loss {tl / len(users):.3f}  (nll {float(nll):.2f} bce {float(bce):.2f} kl {float(kl):.2f} beta {beta:.3f})")
    if (ep + 1) % CK == 0 or ep + 1 == EPOCHS:
        sc = score(); report(f"epoch {ep + 1}", sc)
os.makedirs(os.path.dirname(OUT), exist_ok=True); np.save(OUT, sc); np.save(OUT.replace("_va.npy", "_Rva.npy"), vri)
log(f"saved {OUT} (pool va_rowidx order)")
