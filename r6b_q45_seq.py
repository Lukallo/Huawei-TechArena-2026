#!/usr/bin/env python3
"""Q45 step 0, lineage 1: raw-sequence slate-choice net (no GBDT cache columns, no ft/sph/SVD vectors).

Inputs per event, all from train.npz only:
  * the 10 slate items,
  * the event's own click history (<= 20 clicks strictly before the event, given in the data),
  * the user's last NP impressions before the event (item, clicked flag, gap), restricted to rows before VAL cutoff,
  * raw counts: prior events / clicked events / impression rows, gaps, history span, time bucket, day type.
Item embeddings are learned from scratch. 11-way MNL (10 candidates + no-click). Trained on EVERY event before the
VAL_DAY cutoff with as-of-event inputs (a sequential model: each event only sees strictly earlier rows). Val events are
each user's first event at or after the cutoff (row order = data/pt2tsx24e_Rva.npy), so their pools end at the cutoff.

  SEED=0 TAG=q45seq python r6b_q45_seq.py     -> data/pt2tsx24e_{TAG}_va_seed{SEED}.npy
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

torch.set_num_threads(int(os.environ.get("N_THREADS", 6)))
SEED = int(os.environ.get("SEED", 0)); torch.manual_seed(1000 + SEED); np.random.seed(1000 + SEED)
TAG = os.environ.get("TAG", "q45seq")
D = int(os.environ.get("D", 32)); NP = int(os.environ.get("NP", 60)); HL = 20
EPOCHS = int(os.environ.get("EPOCHS", 5)); BS = int(os.environ.get("BS", 1024)); LR = float(os.environ.get("LR", 2e-3))
WD_EMB = float(os.environ.get("WD_EMB", 0.0)); DROP = float(os.environ.get("DROP", 0.1))
T0, DAY = 1737331200, 86400
CUT = T0 + int(os.environ.get("VAL_DAY", 4)) * DAY

T = np.load("data/train.npz"); NI = 50000
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"].astype(np.int8)
e_ts, e_user, e_tb, e_dt, h_off, h_item, h_ts = (T[k] for k in ("e_ts", "e_user", "e_tb", "e_dt", "h_off", "h_item", "h_ts"))
Rva = np.load("data/pt2tsx24e_Rva.npy"); yva = r_click[Rva].astype(np.float32)
assert (yva == np.load("data/pt2tsx24e_yva.npy")).all()
va_ev = r_ev[Rva].reshape(-1, 10)[:, 0]
assert (r_ev[Rva].reshape(-1, 10) == va_ev[:, None]).all() and (e_ts[va_ev] >= CUT).all()
tr_ev = np.where(e_ts < CUT)[0]
print(f"train events {len(tr_ev):,}, val events {len(va_ev):,}", flush=True)

# ---- the impression pool: rows before CUT, sorted by (user, time); events are time-sorted so r_ev order is time order
pm = e_ts[r_ev] < CUT
pr = np.where(pm)[0]
o = np.lexsort((pr, r_ev[pr], r_user[pr])); pr = pr[o]     # rows of the pool by user, then event (= time order)
pu, pi, pc, pt = r_user[pr], r_item[pr], r_click[pr], e_ts[r_ev[pr]]
assert all((np.diff(pt[a:b]) >= 0).all() for a, b in [(0, 0)])
ustart = np.searchsorted(pu, np.arange(54456)); uend = np.searchsorted(pu, np.arange(54456), "right")
cum_clk = np.r_[0, np.cumsum(pc)]                          # clicked rows = clicked events (<= 1 click per event)


def pool_index(ev):
    """Position in the pool (exclusive end) of each event's strictly-earlier rows, and the user's pool start."""
    u = e_user[ev]; s = ustart[u]
    # rows of the same user with time < event time (an event's own rows have time == event time; val events are > CUT)
    end = s + np.array([np.searchsorted(pt[a:b], t, "left") for a, b, t in zip(s, uend[u], e_ts[ev])])
    return s, end


def tensors(ev, rows):
    n = len(ev); s, end = pool_index(ev)
    nprior = end - s
    P = np.full((n, NP), NI, np.int64); PC = np.zeros((n, NP), np.float32); PG = np.zeros((n, NP), np.float32)
    for j in range(NP):
        has = nprior > j; src = end[has] - 1 - j
        P[has, NP - 1 - j] = pi[src]; PC[has, NP - 1 - j] = pc[src]
        PG[has, NP - 1 - j] = np.log1p((e_ts[ev][has] - pt[src]) / 3600)
    ln = np.diff(h_off)[ev]
    H = np.full((n, HL), NI, np.int64); HG = np.zeros((n, HL), np.float32)
    for j in range(HL):
        has = ln > j; src = h_off[ev][has] + ln[has] - 1 - j
        H[has, HL - 1 - j] = h_item[src]; HG[has, HL - 1 - j] = np.log1p((e_ts[ev][has] - h_ts[src]) / 3600)
    nclk = cum_clk[end] - cum_clk[s]; nevp = nprior / 10
    span = np.where(ln > 0, (e_ts[ev] - h_ts[np.minimum(h_off[ev], len(h_ts) - 1)]) / 3600, 0)
    last_imp = np.where(nprior > 0, (e_ts[ev] - pt[np.maximum(end - 1, 0)]) / 3600, 500)
    last_clk = np.where(ln > 0, HG[:, -1], np.log1p(500))
    S = np.column_stack([np.log1p(ln), np.log1p(nevp), (nclk + 0.63 * 3) / (nevp + 3), np.log1p(nclk),
                         np.log1p(span), np.log1p(ln / (span + 24)), np.log1p(last_imp), last_clk,
                         ((HG < np.log1p(24)) & (H < NI)).sum(1) / 20.0,
                         np.eye(4)[e_tb[ev]], e_dt[ev], (ln >= 20).astype(np.float32)]).astype(np.float32)
    C = r_item[rows].reshape(-1, 10).astype(np.int64); y = r_click[rows].reshape(-1, 10).astype(np.float32)
    return [torch.from_numpy(a) for a in (C, H, HG, P, PC, PG, S)], y


t0 = time.time()
# rows are grouped by event in the stored order: check, then map event -> its 10 rows
ro = np.argsort(r_ev, kind="stable")          # rows of event e: ro[10 e : 10 e + 10] (every event has 10 rows)
assert (r_ev[ro].reshape(-1, 10) == np.arange(len(e_ts))[:, None]).all()
tr_rows = ro.reshape(-1, 10)[tr_ev].ravel()
TR, ytr = tensors(tr_ev, tr_rows); VA, _ = tensors(va_ev, Rva)
print(f"tensors built in {time.time() - t0:.0f}s; S dims {TR[-1].shape[1]}", flush=True)


class Net(nn.Module):
    def __init__(self, ns, d=D):
        super().__init__()
        self.E = nn.Embedding(NI + 1, d, padding_idx=NI); nn.init.normal_(self.E.weight, std=0.1)
        self.b = nn.Embedding(NI + 1, 1, padding_idx=NI); nn.init.zeros_(self.b.weight)
        self.hg = nn.Linear(1, d); self.pg = nn.Linear(2, d)
        self.q = nn.Linear(d, d, bias=False); self.qp = nn.Linear(d, d, bias=False)
        self.s = nn.Sequential(nn.Linear(ns, 64), nn.GELU(), nn.Linear(64, d))
        nin = 7 * d + 6
        self.mlp = nn.Sequential(nn.Linear(nin, 192), nn.GELU(), nn.Dropout(DROP), nn.Linear(192, 64), nn.GELU(), nn.Linear(64, 1))
        self.nc = nn.Sequential(nn.Linear(3 * d + ns, 96), nn.GELU(), nn.Dropout(DROP), nn.Linear(96, 1))

    def forward(self, C, H, HG, P, PC, PG, S):
        d = self.E.embedding_dim
        ec = self.E(C)                                                         # B,10,d
        hm = (H < NI).float(); pmk = (P < NI).float()
        eh = self.E(H); ep = self.E(P)
        hk = eh + self.hg(HG[..., None]); pk = ep + self.pg(torch.stack([PG, PC], -1))
        hmean = (eh * hm[..., None]).sum(1) / hm.sum(1, keepdim=True).clamp(min=1)
        sk = pmk * (1 - PC); ck = pmk * PC
        pskip = (ep * sk[..., None]).sum(1) / sk.sum(1, keepdim=True).clamp(min=1)
        pall = (ep * pmk[..., None]).sum(1) / pmk.sum(1, keepdim=True).clamp(min=1)
        # candidate-aware attention over history clicks and over prior impressions
        a = torch.einsum("bcd,bhd->bch", self.q(ec), hk) / d ** 0.5
        a = a.masked_fill(hm[:, None] == 0, -1e4).softmax(-1) * (hm.sum(1) > 0).float()[:, None, None]
        uh = torch.einsum("bch,bhd->bcd", a, hk)
        ap = torch.einsum("bcd,bpd->bcp", self.qp(ec), pk) / d ** 0.5
        ap = ap.masked_fill(pmk[:, None] == 0, -1e4).softmax(-1) * (pmk.sum(1) > 0).float()[:, None, None]
        up = torch.einsum("bcp,bpd->bcd", ap, pk)
        slate = ec.mean(1, keepdim=True)
        # raw repeat features
        rh = (C[:, :, None] == H[:, None]).float(); rp = (C[:, :, None] == P[:, None]).float()
        rep = torch.stack([rh.sum(-1), (rh * HG[:, None]).sum(-1) / rh.sum(-1).clamp(min=1),
                           rp.sum(-1), (rp * PC[:, None]).sum(-1), (rp * PG[:, None]).sum(-1) / rp.sum(-1).clamp(min=1),
                           (rh.sum(-1) > 0).float()], -1)
        rep = torch.log1p(rep.clamp(min=0))
        su = self.s(S)
        z = torch.cat([ec * hmean[:, None], ec * uh, ec * pskip[:, None], ec * pall[:, None], ec * up, ec * slate,
                       ec * su[:, None], rep], -1)
        u = self.mlp(z).squeeze(-1) + self.b(C).squeeze(-1)
        v = self.nc(torch.cat([hmean, pall, su, S], -1))
        return torch.cat([u, v], 1)


def predict(m, X, bs=4096):
    m.eval(); out = []
    with torch.no_grad():
        for s0 in range(0, len(X[0]), bs):
            out.append(torch.softmax(m(*[t[s0:s0 + bs] for t in X]), 1)[:, :10].numpy())
    return np.concatenate(out).ravel()


m = Net(TR[-1].shape[1])
emb = [m.E.weight, m.b.weight]; rest = [p for n, p in m.named_parameters() if n not in ("E.weight", "b.weight")]
opt = torch.optim.AdamW([{"params": rest, "weight_decay": 1e-4}, {"params": emb, "weight_decay": WD_EMB}], lr=LR)
n = len(TR[0]); steps = EPOCHS * ((n + BS - 1) // BS)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
yt = torch.from_numpy(ytr); tgt = torch.where(yt.sum(1) > 0, yt.argmax(1), torch.full((n,), 10, dtype=torch.long))
for ep in range(EPOCHS):
    m.train(); perm = torch.randperm(n); tot = 0.0; t1 = time.time()
    for s0 in range(0, n, BS):
        idx = perm[s0:s0 + BS]
        loss = nn.functional.cross_entropy(m(*[t[idx] for t in TR]), tgt[idx])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        tot += loss.item() * len(idx)
    p = predict(m, VA)
    print(f"epoch {ep + 1}/{EPOCHS} loss {tot / n:.5f} ({time.time() - t1:.0f}s) val AUC {roc_auc_score(yva, p):.5f}", flush=True)
out = f"data/pt2tsx24e_{TAG}_va_seed{SEED}.npy"
np.save(out, p.astype(np.float32)); print("saved", out, flush=True)
