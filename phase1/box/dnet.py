#!/usr/bin/env python3
"""Idea D: neural 11-way choice model on raw IDs over all impressions (every train event before the cutoff, clicked
or not; outside option = no click). Separate family, no backbone, no pipeline features.

  score_j = <u, v_j> + b_j + <s, w_j>      u = f(user-ID emb, attention-pooled event history items)   s = mean of the slate's item embs
  outside = MLP(u)
Leak rule: no impression profile (it would contain training events' own labels); history h_item is the
event's own pre-event click history (given for eval too); the slate is the scored slate.

  MODE=val   OUT=box/work/dnet TAG=d64 python box/dnet.py   # train on events < day 4, score day-4..7 first events
  MODE=final OUT=box/work/dnet TAG=d64 python box/dnet.py   # train on events < day 7, score eval
  knobs: DIM (64), EPOCHS (12), LR (2e-3), SEED (0), N_THREADS (16), HL (30 history items)
Outputs OUT/fam_{TAG}_pva_bag.npy + _Rva.npy (val) or OUT/l1/fam_{TAG}_ev.npy + OUT/fam_{TAG}_Rev.npy (final).
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
MODE = os.environ.get("MODE", "val"); OUT = os.environ["OUT"]; TAG = os.environ.get("TAG", "d64")
DIM = int(os.environ.get("DIM", 64)); EPOCHS = int(os.environ.get("EPOCHS", 12)); LR = float(os.environ.get("LR", 2e-3))
SEED = int(os.environ.get("SEED", 0)); HL = int(os.environ.get("HL", 30))
torch.set_num_threads(int(os.environ.get("N_THREADS", 16))); torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
os.makedirs(f"{OUT}/l1", exist_ok=True)
DAY, T0 = 86400, 1737331200; NU, NI = 54456, 50000
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
c = T0 + (4 if MODE == "val" else 7) * DAY


def by_event(D):
    o = np.argsort(D["r_ev"], kind="stable")
    return o.reshape(-1, 10), D["r_item"][o].reshape(-1, 10)


def hist(D, evs):
    off = D["h_off"]; H = np.full((len(evs), HL), NI, np.int64)        # NI = padding index
    ln = off[evs + 1] - off[evs]
    for j in range(HL):
        has = ln > j; H[has, HL - 1 - j] = D["h_item"][off[evs[has] + 1] - 1 - j]
    return H


# users with impressions strictly before c (their ID embedding is used; others get a zero ID vector)
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < c
mu, mi, mts, mc = T["r_user"][m], T["r_item"][m], r_ts[m], T["r_click"][m]
seen_user = np.zeros(NU, bool); seen_user[mu] = True
say(f"profile: {m.sum():,} pre-cutoff impressions, users {seen_user.sum():,}")

# training events: all train events before c (clicked or not)
rows_tr, items_tr = by_event(T); ev_ts = T["e_ts"]
tr = np.flatnonzero(ev_ts < c)
ytr = T["r_click"][rows_tr[tr]]; pos_tr = np.where(ytr.max(1) == 1, ytr.argmax(1), 10)
Utr = T["e_user"][tr]; Htr = hist(T, tr); Itr = items_tr[tr]
if MODE == "val":
    te_ev = np.flatnonzero((ev_ts >= c) & (ev_ts < T0 + 7 * DAY))
    _, f = np.unique(T["e_user"][te_ev], return_index=True); te_ev = te_ev[f]
    Ute, Hte, Ite = T["e_user"][te_ev], hist(T, te_ev), items_tr[te_ev]
    Rte = rows_tr[te_ev].ravel(); yte = T["r_click"][Rte]
else:
    rows_ev, items_ev = by_event(E); te_ev = np.arange(len(E["e_ts"]))
    Ute, Hte, Ite = E["e_user"], hist(E, te_ev), items_ev; Rte = rows_ev.ravel(); yte = None
say(f"{MODE}: {len(tr):,} training events ({(pos_tr < 10).mean():.3f} clicked), {len(Ute):,} scored events")


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.iv = nn.Embedding(NI + 1, DIM, padding_idx=NI); s.ib = nn.Embedding(NI + 1, 1, padding_idx=NI)
        s.iw = nn.Embedding(NI + 1, DIM, padding_idx=NI); s.uv = nn.Embedding(NU, DIM)
        s.att = nn.Linear(DIM, 1); s.mix = nn.Sequential(nn.Linear(2 * DIM + 2, 2 * DIM), nn.GELU(), nn.Linear(2 * DIM, DIM))
        s.out = nn.Sequential(nn.Linear(2 * DIM, DIM), nn.GELU(), nn.Linear(DIM, 1))
        for e in (s.iv, s.iw, s.uv):
            nn.init.normal_(e.weight, 0, 0.05)

    def forward(s, u, h, it, seen):
        hm = (h < NI).float(); hv = s.iv(h)
        a = s.att(hv).squeeze(-1).masked_fill(hm == 0, -1e4); a = torch.softmax(a, 1) * (hm.sum(1, keepdim=True) > 0)
        hpool = (a.unsqueeze(-1) * hv).sum(1)
        uid = s.uv(u) * seen.unsqueeze(-1)
        uu = s.mix(torch.cat([hpool, uid, hm.mean(1, keepdim=True), seen.unsqueeze(-1)], 1))
        iv = s.iv(it); sv = iv.mean(1)
        z = (uu.unsqueeze(1) * iv).sum(-1) + s.ib(it).squeeze(-1) + (sv.unsqueeze(1) * s.iw(it)).sum(-1)
        z0 = s.out(torch.cat([uu, sv], 1))
        return torch.cat([z, z0], 1)


net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-5)
tt = lambda a: torch.from_numpy(np.ascontiguousarray(a))


def batch_inputs(U, H, I, idx, train):
    u = U[idx]; sn = seen_user[u].astype(np.float32)
    if train:                                                          # user-ID dropout so unseen users are covered
        sn = sn * (rng.random(len(idx)) > 0.2)
    return tt(u), tt(H[idx]), tt(I[idx]), tt(sn)


def predict(U, H, I):
    net.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(U), 50000):
            idx = np.arange(s, min(s + 50000, len(U)))
            z = net(*batch_inputs(U, H, I, idx, False))
            out.append((torch.log_softmax(z, 1)[:, :10]).numpy())
    net.train(); return np.concatenate(out).ravel()


B = 2048; nb = (len(tr) + B - 1) // B
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * nb)
for ep in range(EPOCHS):
    perm = rng.permutation(len(tr)); tot = 0.0
    for s in range(0, len(tr), B):
        idx = perm[s:s + B]
        z = net(*batch_inputs(Utr, Htr, Itr, idx, True))
        loss = Fn.cross_entropy(z, tt(pos_tr[idx]))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(idx)
    msg = f"epoch {ep + 1}/{EPOCHS}: loss {tot / len(tr):.4f}"
    if yte is not None and (ep % 3 == 2 or ep == EPOCHS - 1):
        msg += f"  val AUC {roc_auc_score(yte, predict(Ute, Hte, Ite)):.5f}"
    say(msg)
p = predict(Ute, Hte, Ite)
if MODE == "val":
    np.save(f"{OUT}/fam_{TAG}_pva_bag.npy", p); np.save(f"{OUT}/fam_{TAG}_Rva.npy", Rte)
    say(f"VAL {TAG}: AUC {roc_auc_score(yte, p):.5f}"); open(f"{OUT}/fam_{TAG}_VAL_DONE", "w").close()
else:
    np.save(f"{OUT}/l1/fam_{TAG}_ev.npy", p); np.save(f"{OUT}/fam_{TAG}_Rev.npy", Rte)
    say(f"wrote {OUT}/l1/fam_{TAG}_ev.npy"); open(f"{OUT}/fam_{TAG}_FINAL_DONE", "w").close()
