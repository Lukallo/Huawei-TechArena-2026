#!/usr/bin/env python3
"""FreshMF: a per-user likelihood-fitted choice model, as a diverse family for the blend (issue #23).

Every other model we have scores users with the skip-aware Rocchio average of item vectors. This one gives each user
a FREE taste vector u (and a no-click offset) fitted by maximum likelihood on their own slates, so its errors on the
user side are made differently. The idea comes from another team's public package; this is our own code.

Per event, an exact 11-way softmax (10 candidates + no click):
    U_j    = u . v_j + b_j + w . f_j                f_j = cosine of v0_j to the history (mean, max, recent),
                                                          repeat flag, log repeat count, repeat decays (12h, 72h)
    U_none = c0 + o_u
v0 are fixed SVD item vectors (generic MF, not our fine-tuned sphere), u, v and b are learned with weight decay.
Trained on events before the cutoff minus one day, early-stopped on that last day.

  python freshmf.py                 # VAL_DAY=4: writes data/fm_val.npy (per-row log-probabilities, ovn_Rva order)
  FINAL=1 python freshmf.py         # all train events: writes data/fm_ev.npz (rowid, logp)
"""
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score

env = lambda k, v: type(v)(os.environ.get(k, v))
DIM, EPOCHS, LR, WD, BS, FINAL = env("DIM", 16), env("EPOCHS", 12), env("LR", 3e-3), env("WD", 1e-4), env("BS", 2048), env("FINAL", 0)
torch.manual_seed(0); torch.set_num_threads(14); rng = np.random.default_rng(0)
DAY, T0 = 86400, 1737331200
c = T0 + 7 * DAY if FINAL else T0 + env("VAL_DAY", 4) * DAY
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

T = dict(np.load("data/train.npz")); meta = np.load("data/meta.npz"); NI, NU = int(meta["n_items"]), int(meta["n_users"])
PAD = NI


def events(D, labels):
    rows = np.argsort(D["r_ev"], kind="stable").reshape(-1, 10); n = len(D["e_ts"])
    C = D["r_item"][rows].astype(np.int64)
    H = np.full((n, 20), PAD, np.int64); A = np.zeros((n, 20), np.float32); hl = np.diff(D["h_off"])
    for j in range(20):
        ok = hl > j; src = D["h_off"][1:][ok] - 1 - j
        H[ok, 19 - j] = D["h_item"][src]; A[ok, 19 - j] = (D["e_ts"][ok] - D["h_ts"][src]) / 3600
    tg = None
    if labels:
        Y = D["r_click"][rows]; tg = np.where(Y.max(1) == 1, Y.argmax(1), 10)
    return C, H, A, D["e_user"].astype(np.int64), tg, rows


C, H, A, eu, tgt, _ = events(T, True); ets = T["e_ts"]
pre = np.where(ets < c)[0]; tr = pre[ets[pre] < c - DAY]; es = pre[ets[pre] >= c - DAY]
# fixed generic item vectors for the history-similarity features: truncated SVD of the user x item click matrix
pc = pre[tgt[pre] < 10]
Xm = sp.csr_matrix((np.ones(len(pc)), (eu[pc], C[pc, tgt[pc]])), shape=(NU, NI)); Xm.data = np.log1p(Xm.data)
_, s_, Vt_ = svds(Xm.astype(np.float64), k=32, random_state=0)
V0 = Vt_.T * np.sqrt(s_); V0 = V0 / (np.linalg.norm(V0, axis=1, keepdims=True) + 1e-9)
V0 = torch.from_numpy(np.vstack([V0, np.zeros((1, 32))]).astype(np.float32))
log(f"{len(tr):,} training events, {len(es):,} early-stopping events")


class FreshMF(nn.Module):
    def __init__(self):
        super().__init__()
        self.u = nn.Embedding(NU, DIM); self.v = nn.Embedding(NI + 1, DIM, padding_idx=PAD)
        self.b = nn.Embedding(NI + 1, 1, padding_idx=PAD); self.o = nn.Embedding(NU, 1)
        for e in (self.u, self.v):
            nn.init.normal_(e.weight, std=0.05)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.o.weight)
        self.w = nn.Parameter(torch.zeros(7)); self.c0 = nn.Parameter(torch.tensor(1.5))

    def forward(self, u, c, h, a):
        v0c, v0h = V0[c], V0[h]; vis = (h != PAD).float()
        sim = torch.einsum("bjd,bkd->bjk", v0c, v0h)
        n = vis.sum(1, keepdim=True).clamp(min=1)
        mean = (sim * vis[:, None]).sum(2) / n
        peak = torch.where(vis.sum(1, keepdim=True) > 0, sim.masked_fill(vis[:, None] == 0, -1).max(2).values, torch.zeros_like(mean))
        wr = torch.exp(-a / 72) * vis; recent = (sim * wr[:, None]).sum(2) / wr.sum(1, keepdim=True).clamp(min=1e-6)
        rep = (c[:, :, None] == h[:, None, :]).float() * vis[:, None]
        f = torch.stack([mean, peak, recent, rep.amax(2), torch.log1p(rep.sum(2)),
                         (rep * torch.exp(-a / 12)[:, None]).sum(2), (rep * torch.exp(-a / 72)[:, None]).sum(2)], 2)
        U = (self.u(u)[:, None] * self.v(c)).sum(2) + self.b(c).squeeze(2) + f @ self.w
        return torch.cat([U, (self.c0 + self.o(u)).expand(-1, 1)], 1)


m = FreshMF(); opt = torch.optim.Adam(m.parameters(), lr=LR); lossf = nn.CrossEntropyLoss()
tt = lambda x: torch.from_numpy(np.ascontiguousarray(x))


def predict(ev, Cx, Hx, Ax, ux):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(ev), 8192):
            e = ev[i:i + 8192]; out.append(m(tt(ux[e]), tt(Cx[e]), tt(Hx[e]), tt(Ax[e])).numpy())
    m.train(); return np.concatenate(out)


best = (1e9, None, 0)
for ep in range(EPOCHS):
    perm = rng.permutation(tr); tot = 0.0
    for i in range(0, len(perm), BS):
        e = perm[i:i + BS]; uu = tt(eu[e]); cc = tt(C[e])
        loss = lossf(m(uu, cc, tt(H[e]), tt(A[e])), tt(tgt[e]))
        reg = WD * ((m.u(uu) ** 2).sum(1).mean() + (m.v(cc) ** 2).sum(2).mean() + (m.o(uu) ** 2).mean())
        opt.zero_grad(); (loss + reg).backward(); opt.step(); tot += loss.item() * len(e)
    L = predict(es, C, H, A, eu); nll = float(-np.mean(L[np.arange(len(es)), tgt[es]] - np.logaddexp.reduce(L, 1)))
    log(f"epoch {ep + 1}: train NLL {tot / len(perm):.4f}  early-stop NLL {nll:.4f}")
    if nll < best[0]:
        best = (nll, {k: v.clone() for k, v in m.state_dict().items()}, ep + 1)
    elif ep + 1 - best[2] >= 2:
        break
m.load_state_dict(best[1]); log(f"best epoch {best[2]}")

if FINAL:
    Ev = dict(np.load("data/eval.npz")); CV, HV, AV, uV, _, rowsV = events(Ev, False)
    L = predict(np.arange(len(CV)), CV, HV, AV, uV); lp = (L - np.logaddexp.reduce(L, 1, keepdims=True))[:, :10]
    np.savez("data/fm_ev.npz", rowid=Ev["r_rowid"][rowsV].ravel(), logp=lp.ravel().astype(np.float32))
    log("wrote data/fm_ev.npz")
else:
    R = np.load("data/ovn_Rva.npy"); va = T["r_ev"][R].reshape(-1, 10)[:, 0]
    assert (C[va] == T["r_item"][R].reshape(-1, 10)).all()
    L = predict(va, C, H, A, eu); lp = (L - np.logaddexp.reduce(L, 1, keepdims=True))[:, :10].ravel()
    y = np.load("data/ovn_yva.npy"); np.save("data/fm_val.npy", lp.astype(np.float32))
    Y = y.reshape(-1, 10); hs = Y.max(1) == 1; S = lp.reshape(-1, 10)[hs]; sc = (S * Y[hs]).sum(1)[:, None]
    w = ((sc > S) + 0.5 * (sc == S)).sum(1).mean() / 9 - 1 / 18
    log(f"FreshMF val: global AUC {roc_auc_score(y, lp):.5f}, within-event {w:.4f}; wrote data/fm_val.npy")
