#!/usr/bin/env python3
"""EmbNet: a choice model on raw ids, built to be a DIFFERENT family from the LightGBM/SlateNet stack (both read the
same 141-feature table). It sees only item ids, the user's logged clicks before the event and a few counts:

  per candidate j:  u_j = s * <q, e_j> + b_j + MLP([<q,e_j>, max_k <h_k,e_j>, repeats, prior impressions, gaps])
  no click:         u_0 = MLP([history size, past events, past click rate, gap since last event, max/lse of u_j])
  q = mean of the embeddings of the user's last <= K logged clicks before the event (warm-up included)
  loss: 11-way softmax (10 candidates + no click); prediction = candidate share.

Item embeddings start from the click-log fine-tuned vectors (pipeline FT_LOGW cache) and are pulled back to them
by an L2 penalty (free embeddings overfit in earlier attempts). Training events: all events in [day 1, c).

  python embnet.py val     # VAL_DAY=4: train before day 4, score the eval-like split aligned with $DATA_DIR/s4_yva.npy
  python embnet.py final   # train before day 7, write $DATA_DIR/emb_ev_seed{SEED}.npy aligned with final_Rev.npy
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

MODE = sys.argv[1] if len(sys.argv) > 1 else "val"
sys.argv = sys.argv[:1]
os.environ.setdefault("K_SVD", "14")
import pipeline as P  # noqa: E402  (data, click log)

torch.set_num_threads(int(os.environ.get("N_THREADS", 4)))
SEED = int(os.environ.get("SEED", 0)); torch.manual_seed(SEED); np.random.seed(SEED)
K = int(os.environ.get("HK", 64))            # history clicks per event
EPOCHS = int(os.environ.get("EPOCHS", 6))
LAM = float(os.environ.get("LAM", 1e-3))     # pull of item embeddings toward their initial vectors
BS = 1024
VAL_DAY = float(os.environ.get("VAL_DAY", 4))
T, E, NI, NU, DATA = P.T, P.E, P.NI, P.NU, P.DATA
c = int(P.T0 + (VAL_DAY if MODE == "val" else 7) * P.DAY)
log = P.log


# ---------------------------------------------------------------- per-event inputs
def by_event(D):
    o = np.argsort(D["r_ev"], kind="stable")
    return o.reshape(-1, 10)  # row ids of each event, in r_ev order


def hist_matrix(eu, ets):
    """Last <= K logged clicks of user eu strictly before time ets (items, hours before the event)."""
    key = P.L_u.astype(np.int64) * (1 << 34) + P.L_ts
    o = np.argsort(key, kind="stable"); ks = key[o]; it = P.L_i[o]; ts = P.L_ts[o]
    pos = np.searchsorted(ks, eu.astype(np.int64) * (1 << 34) + ets, "left")
    st = np.searchsorted(ks, eu.astype(np.int64) * (1 << 34), "left")
    n = pos - st
    H = np.full((len(eu), K), NI, np.int64); G = np.zeros((len(eu), K), np.float32)
    for j in range(K):
        has = n > j; src = pos[has] - 1 - j
        H[has, j] = it[src]; G[has, j] = np.log1p((ets[has] - ts[src]) / 3600)
    return H, G, np.minimum(n, 10_000).astype(np.float32)


def exposure(rows_T, rows_E):
    """Per impression row: earlier impressions of the same item to the same user and hours since the last one."""
    u = np.concatenate([T["r_user"], E["r_user"]]).astype(np.int64)
    i = np.concatenate([T["r_item"], E["r_item"]]).astype(np.int64)
    ts = np.concatenate([T["r_ts"], E["e_ts"][E["r_ev"]]])
    key = u * NI + i
    o = np.lexsort((ts, key)); ks = key[o]; tso = ts[o]
    grp_start = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    first = np.repeat(grp_start, np.diff(np.r_[grp_start, len(ks)]))
    # earlier impressions = position in group, minus same-timestamp rows (same event cannot see itself)
    rank = np.arange(len(ks)) - first
    prev_ts = np.where(rank > 0, tso[np.maximum(np.arange(len(ks)) - 1, 0)], -1)
    prev_ts = np.where(prev_ts == tso, -1, prev_ts)  # duplicate in the same event: treat as unseen gap
    cnt = np.empty(len(ks), np.float32); cnt[o] = rank
    gap = np.empty(len(ks), np.float32); gap[o] = np.where(prev_ts >= 0, np.log1p((tso - prev_ts) / 3600), -1)
    nT = len(T["r_user"])
    return (cnt[:nT][rows_T] if rows_T is not None else None, gap[:nT][rows_T] if rows_T is not None else None,
            cnt[nT:][rows_E] if rows_E is not None else None, gap[nT:][rows_E] if rows_E is not None else None)


def user_events():
    """Per event (train then eval, in each file's event order): past events, past slate clicks, hours since last event."""
    eu = np.concatenate([T["e_user"], E["e_user"]]).astype(np.int64); ets = np.concatenate([T["e_ts"], E["e_ts"]])
    clk = np.concatenate([np.bincount(T["r_ev"], weights=T["r_click"], minlength=len(T["e_ts"])), np.zeros(len(E["e_ts"]))])
    o = np.lexsort((ets, eu)); euo = eu[o]
    st = np.r_[0, np.flatnonzero(np.diff(euo)) + 1]; first = np.repeat(st, np.diff(np.r_[st, len(euo)]))
    rank = np.arange(len(o)) - first
    cs = np.cumsum(clk[o]); cprev = cs - clk[o] - np.where(first > 0, cs[first - 1], 0)
    tprev = np.where(rank > 0, ets[o][np.maximum(np.arange(len(o)) - 1, 0)], -1)
    nev = np.empty(len(o), np.float32); nev[o] = rank
    ncl = np.empty(len(o), np.float32); ncl[o] = cprev
    gap = np.empty(len(o), np.float32); gap[o] = np.where(tprev >= 0, np.log1p((ets[o] - tprev) / 3600), -1)
    nT = len(T["e_ts"])
    return (nev[:nT], ncl[:nT], gap[:nT]), (nev[nT:], ncl[nT:], gap[nT:])


def build(D, evs, R, clicks):
    """Tensors for events evs of file D; R = (n_ev x 10) row ids; clicks = (n_ev x 10) labels or None."""
    log(f"  building {len(evs):,} events")
    eu, ets = D["e_user"][evs], D["e_ts"][evs]
    H, G, nh = hist_matrix(eu, ets)
    cand = D["r_item"][R].astype(np.int64)
    ex_cnt, ex_gap = EXPO[D is E]
    cnt, gap = ex_cnt[R], ex_gap[R]
    nev, ncl, egap = UEV[D is E]
    U = np.stack([np.log1p(nh), np.log1p(nev[evs]), (ncl[evs] + 1) / (nev[evs] + 2), egap[evs]], 1).astype(np.float32)
    y = None
    if clicks is not None:
        y = np.where(clicks.max(1) == 1, clicks.argmax(1), 10)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    return dict(cand=t(cand), H=t(H), G=t(G), cnt=t(np.log1p(cnt).astype(np.float32)), gap=t(gap.astype(np.float32)),
                U=t(U), y=None if y is None else t(y.astype(np.int64)))


# ---------------------------------------------------------------- model
class EmbNet(nn.Module):
    def __init__(self, V0, b0):
        super().__init__()
        d = V0.shape[1]
        self.emb = nn.Embedding(NI + 1, d, padding_idx=NI)
        with torch.no_grad():
            self.emb.weight[:NI] = torch.from_numpy(V0); self.emb.weight[NI] = 0
        self.register_buffer("E0", self.emb.weight.detach().clone())
        self.bias = nn.Embedding(NI + 1, 1)
        with torch.no_grad():
            self.bias.weight[:NI, 0] = torch.from_numpy(b0); self.bias.weight[NI] = 0
        self.s = nn.Parameter(torch.ones(1))
        self.cmlp = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 1))
        self.umlp = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, b):
        h = self.emb(b["H"]); m = (b["H"] < NI).float()                     # B x K x d
        q = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)   # B x d
        e = self.emb(b["cand"])                                              # B x 10 x d
        dot = torch.einsum("bd,bjd->bj", q, e)
        hk = torch.einsum("bkd,bjd->bjk", h, e).masked_fill(m[:, None, :] == 0, -1e4)
        mx = hk.max(2).values.clamp(min=-10)
        rep = (b["H"][:, None, :] == b["cand"][..., None]).float()            # B x 10 x K
        nrep = torch.log1p(rep.sum(2))
        lastrep = (rep * torch.exp(-b["G"][:, None, :])).max(2).values      # recency of the latest repeat
        f = torch.stack([dot, mx, nrep, lastrep, b["cnt"], b["gap"], (b["gap"] < 0).float()], 2)
        u = self.s * dot + self.bias(b["cand"])[..., 0] + self.cmlp(f)[..., 0]
        z = torch.stack([u.max(1).values, torch.logsumexp(u, 1)], 1)
        u0 = self.umlp(torch.cat([b["U"], z], 1))
        return torch.cat([u, u0], 1)                                         # B x 11

    def reg(self):
        return LAM * ((self.emb.weight - self.E0) ** 2).sum(1).mean()


def batches(D, idx):
    for s in range(0, len(idx), BS):
        r = idx[s:s + BS]
        yield {k: (v[r] if v is not None else None) for k, v in D.items()}


def predict(model, D):
    model.eval(); out = []
    with torch.no_grad():
        for b in batches(D, np.arange(len(D["cand"]))):
            out.append(torch.softmax(model(b), 1)[:, :10].numpy())
    model.train()
    return np.concatenate(out)


def train(Dtr, V0, b0, val=None):
    model = EmbNet(V0, b0)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    n = len(Dtr["cand"])
    for ep in range(EPOCHS):
        t0 = time.time(); perm = np.random.permutation(n); tot = 0.0
        for b in batches(Dtr, perm):
            loss = nn.functional.cross_entropy(model(b), b["y"]) + model.reg()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b["y"])
        msg = f"  epoch {ep + 1}/{EPOCHS}: loss {tot / n:.4f} ({time.time() - t0:.0f}s)"
        if val is not None:
            p = predict(model, val[0]); msg += f"  val AUC {roc_auc_score(val[1].ravel(), p.ravel()):.5f}"
        log(msg)
    return model


if __name__ == "__main__":
    ft = f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e16_lw0.3.npz"
    if not os.path.exists(ft):
        sys.exit(f"missing {ft}: run pipeline with FT_LOGW=0.3 FT_EPOCHS=16 for this cutoff first")
    z = np.load(ft); V0, b0 = z["V"].astype(np.float32), z["b"][:, 0].astype(np.float32)
    RT = by_event(T)
    _ue = user_events(); UEV = {False: _ue[0], True: _ue[1]}
    tr = np.where((T["e_ts"] >= P.T0 + P.DAY) & (T["e_ts"] < c))[0]
    if MODE == "val":
        Rva = np.load(f"{DATA}/s4_Rva.npy").reshape(-1, 10); yva = np.load(f"{DATA}/s4_yva.npy")
        vev = T["r_ev"][Rva[:, 0]]
        cT, gT, _, _ = exposure(np.arange(len(T["r_user"])), None)
        EXPO = {False: (cT, gT)}
        Dva = build(T, vev, Rva, None)
        Dtr = build(T, tr, RT[tr], T["r_click"][RT[tr]])
        log(f"train events {len(tr):,}, val events {len(vev):,}")
        model = train(Dtr, V0, b0, (Dva, yva.reshape(-1, 10)))
        p = predict(model, Dva).ravel()
        np.save(f"{DATA}/s4_emb_va_seed{SEED}.npy", p)
        log(f"VAL EmbNet AUC {roc_auc_score(yva, p):.5f}")
        for nm in ("pva_bag", "mnl_va_seed0"):
            f = f"{DATA}/s4_{nm}.npy"
            if os.path.exists(f):
                from scipy.stats import rankdata
                q = np.load(f); r1, r2 = rankdata(p) / len(p), rankdata(q) / len(q)
                log(f"  vs {nm}: spearman {np.corrcoef(r1, r2)[0, 1]:.4f}  rank-avg 50/50 {roc_auc_score(yva, r1 + r2):.5f}"
                    f"  (alone {roc_auc_score(yva, q):.5f})")
    else:
        rows = np.load(f"{DATA}/final_Rev.npy").reshape(-1, 10)
        cT, gT, cE, gE = exposure(np.arange(len(T["r_user"])), np.arange(len(E["r_user"])))
        EXPO = {False: (cT, gT), True: (cE, gE)}
        evs = E["r_ev"][rows[:, 0]]
        Dev = build(E, evs, rows, None)
        Dtr = build(T, tr, RT[tr], T["r_click"][RT[tr]])
        model = train(Dtr, V0, b0)
        p = predict(model, Dev).ravel()
        np.save(f"{DATA}/emb_ev_seed{SEED}.npy", p); log(f"saved {DATA}/emb_ev_seed{SEED}.npy")
