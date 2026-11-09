#!/usr/bin/env python3
"""ChoiceNet: neural choice model that learns the taste geometry from raw clicks and skips (docs/NEURAL_CHOICE_LIT.md).

Each event is an exact 11-way choice (10 candidates + no click). The user is represented by ALL of their past tokens
before the cutoff: warm-up clicks (history column, before T0), clicked items of their events, and skipped candidates
(tagged by whether that event had a click). For a training event the tokens of the event itself are masked out
(leave-one-event-out), and so are the user's later tokens on any of the current candidates (a later click or re-show
of an item implies an earlier click), so the label never enters its own input. Taste is static (verified), so tokens from the
user's other events are fair evidence; validation events see every token before the cutoff.

Candidate utility, per the design doc:
    U_j = logsumexp_k(u_k . v_j) + w_c v_j.m_click + w_s v_j.m_skip + b_j + MLP(...) + slate-attention term
    U_none = MLP(user summary, log counts, slate summary)
Flags pick the variant: DIM, UNIT (unit-norm items), K (taste vectors per user), BIAS, MLP, SLATE, INIT (rand|svd|ft),
PRIOR (L2 pull of item vectors towards their start), FUTURE (1: also use the user's later tokens; default 0, causal).
  R8:     DIM=8 UNIT=1 K=1 BIAS=0 MLP=0 SLATE=0   (a learned copy of our sphere model; calibration)
  R-free: DIM=32 UNIT=0 K=2 BIAS=1 MLP=1 SLATE=1  (free geometry)

FINAL=1 trains on every train event (early stop on the last day) and writes per-row eval log-probabilities to
data/cn_ev_<TAG>.npz. Otherwise trained on events before the VAL_DAY cutoff (default 4; PRE picks the cached rows, e.g. VAL_DAY=6 PRE=d6_) minus one day, early-stopped on the last day before the cutoff,
evaluated on the pipeline's VAL_DAY=4 rows (ovn_Rva), alone and combined with the pipeline's LightGBM (2-fold
cross-fitted, bootstrap CIs), as in probe.py. Saves validation logits to data/cn_val_<TAG>.npy.

  DIM=32 K=2 TAG=rfree python choicenet.py data
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

D = sys.argv[1]
env = lambda k, v: type(v)(os.environ.get(k, v))
DIM, K, UNIT, BIAS, MLP, SLATE = env("DIM", 32), env("K", 2), env("UNIT", 0), env("BIAS", 1), env("MLP", 1), env("SLATE", 1)
INIT, TAG, SEED, EPOCHS = env("INIT", "rand"), env("TAG", "run"), env("SEED", 0), env("EPOCHS", 14)
LR, WD, DROP, BS = env("LR", 2e-3), env("WD", 1e-4), env("DROP", 0.2), env("BS", 1024)
PRIOR, FUTURE = env("PRIOR", 0.0), env("FUTURE", 0)   # pull towards the initial item vectors; use later tokens
NC_CAP, NS_CAP = env("NC_CAP", 64), env("NS_CAP", 160)
torch.manual_seed(SEED); torch.set_num_threads(env("THREADS", 14)); rng = np.random.default_rng(SEED)
DAY, T0 = 86400, 1737331200
FINAL = env("FINAL", 0)                                                            # 1: train on all train events, score eval
c = T0 + 7 * DAY if FINAL else T0 + env("VAL_DAY", 4) * DAY
PRE = env("PRE", "ovn_")                                                             # cache prefix of the split's rows
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
log(f"config DIM={DIM} K={K} UNIT={UNIT} BIAS={BIAS} MLP={MLP} SLATE={SLATE} INIT={INIT} LR={LR} WD={WD} DROP={DROP} "
    f"PRIOR={PRIOR} FUTURE={FUTURE} seed={SEED}")

T = dict(np.load(f"{D}/train.npz")); meta = np.load(f"{D}/meta.npz"); NI, NU = int(meta["n_items"]), int(meta["n_users"])
PAD = NI
nE = len(T["e_ts"]); eu = T["e_user"].astype(np.int64); ets = T["e_ts"]
rows = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
C = T["r_item"][rows].astype(np.int64); Y = T["r_click"][rows].astype(np.int64)
has = Y.max(1) == 1
tgt = np.where(has, Y.argmax(1), 10)
H = np.full((nE, 20), PAD, np.int64); hl = np.diff(T["h_off"])                    # last 20 clicks, for the repeat flag
for j in range(20):
    ok = hl > j
    H[ok, 19 - j] = T["h_item"][T["h_off"][1:][ok] - 1 - j]
REP = (C[:, :, None] == H[:, None, :]).any(2).astype(np.float32)
if FINAL:                                                                          # append the eval events after the train events
    Ev = dict(np.load(f"{D}/eval.npz")); nV = len(Ev["e_ts"]); rowsV = np.argsort(Ev["r_ev"], kind="stable").reshape(-1, 10)
    CV = Ev["r_item"][rowsV].astype(np.int64); HV = np.full((nV, 20), PAD, np.int64); hlV = np.diff(Ev["h_off"])
    for j in range(20):
        ok = hlV > j
        HV[ok, 19 - j] = Ev["h_item"][Ev["h_off"][1:][ok] - 1 - j]
    C = np.vstack([C, CV]); REP = np.vstack([REP, (CV[:, :, None] == HV[:, None, :]).any(2).astype(np.float32)])
    Y = np.vstack([Y, np.zeros((nV, 10), np.int64)]); has = np.r_[has, np.zeros(nV, bool)]; tgt = np.r_[tgt, np.full(nV, 10)]
    eu = np.r_[eu, Ev["e_user"].astype(np.int64)]; ets = np.r_[ets, Ev["e_ts"]]

# ---------------------------------------------------------------- user tokens before the cutoff
pre = np.where(ets < c)[0]
hu = eu[np.repeat(np.arange(nE), hl)]
wkey = np.unique((hu * NI + T["h_item"]) * 2**21 + (T["h_ts"] - T["h_ts"].min()) // 60)
wts = (wkey % 2**21) * 60 + T["h_ts"].min(); wm = wts < T0                           # warm-up clicks (no slate)
w_u, w_i = (wkey[wm] // 2**21) // NI, (wkey[wm] // 2**21) % NI
pc = pre[has[pre]]                                                                 # event clicks
c_u, c_i, c_e = eu[pc], C[pc, tgt[pc]], pc
skm = (Y[pre] == 0)                                                                # skipped candidates
s_e = np.repeat(pre, 10).reshape(-1, 10)[skm]; s_i = C[pre][skm]; s_u = eu[s_e]
s_t = np.where(has[s_e], 2, 3)                                                     # 2: skip in a click event, 3: in a no-click event
tok_u = np.r_[w_u, c_u, s_u]; tok_i = np.r_[w_i, c_i, s_i]; tok_e = np.r_[np.full(len(w_u), -1), c_e, s_e]
tok_t = np.r_[np.zeros(len(w_u), np.int64), np.ones(len(c_u), np.int64), s_t]
tok_s = np.r_[wts[wm], ets[c_e], ets[s_e]].astype(np.int64)
isclk = tok_t <= 1
log(f"{D}: {NU:,} users, {NI:,} items; tokens before cutoff: {len(w_u):,} warm-up clicks, {len(c_u):,} event clicks, "
    f"{len(s_u):,} skips")
n_ev_u = np.bincount(eu[pre], minlength=NU); n_cl_u = np.bincount(eu[pc], minlength=NU)


def pack(sel, cap, seed):
    """Per-user padded token matrix (NU, cap) of item / event / type, random subset when a user has more than cap."""
    r = np.random.default_rng(seed)
    u, i, e, t, s = tok_u[sel], tok_i[sel], tok_e[sel], tok_t[sel], tok_s[sel]
    o = np.lexsort((r.random(len(u)), u)); u, i, e, t, s = u[o], i[o], e[o], t[o], s[o]
    st = np.searchsorted(u, np.arange(NU)); pos = np.arange(len(u)) - st[u]; k = pos < cap
    I = np.full((NU, cap), PAD, np.int64); Ev = np.full((NU, cap), -2, np.int64); Ty = np.zeros((NU, cap), np.int64)
    Ts = np.zeros((NU, cap), np.int64)
    I[u[k], pos[k]] = i[k]; Ev[u[k], pos[k]] = e[k]; Ty[u[k], pos[k]] = t[k]; Ts[u[k], pos[k]] = s[k]
    return I, Ev, Ty, Ts


tr_all = pre; es = tr_all[ets[tr_all] >= c - DAY]; tr = tr_all[ets[tr_all] < c - DAY]
if FINAL:
    va = nE + np.arange(nV)
else:
    Rva = np.load(f"{D}/{PRE}Rva.npy"); yva = np.load(f"{D}/{PRE}yva.npy").reshape(-1, 10)
    va = T["r_ev"][Rva].reshape(-1, 10)[:, 0]
    assert (C[va] == T["r_item"][Rva].reshape(-1, 10)).all(), "validation candidate order differs from the cache"
log(f"{len(tr):,} training events, {len(es):,} early-stopping events, {len(va):,} validation events; "
    f"clicks per user median {np.median(np.bincount(tok_u[isclk], minlength=NU)):.0f} (cap {NC_CAP}), "
    f"skips per user median {np.median(np.bincount(tok_u[~isclk], minlength=NU)):.0f} (cap {NS_CAP})")

V_init = None
if INIT == "ft":                                                                   # warm start: pipeline's fine-tuned vectors
    V_init = np.load(f"{D}/ft_c{int(c)}_k14_r0.4_c0.35_e8.npz")["V"].astype(np.float32)
    assert V_init.shape[1] == DIM, "INIT=ft needs DIM=14"
    V_init = (V_init - V_init.mean(0)) / V_init.std() * 0.1
if INIT == "svd":                                                                  # generic MF start, as probe.py
    import scipy.sparse as sp
    from scipy.sparse.linalg import svds
    Xm = sp.csr_matrix((np.ones(isclk.sum()), (tok_u[isclk], tok_i[isclk])), shape=(NU, NI)); Xm.data = np.log1p(Xm.data)
    _, s_, Vt_ = svds(Xm.astype(np.float64), k=DIM, random_state=0)
    V_init = (Vt_.T * np.sqrt(s_)).astype(np.float32); V_init /= V_init.std() / 0.1


class ChoiceNet(nn.Module):
    def __init__(self, d=DIM):
        super().__init__()
        self.E = nn.Embedding(NI + 1, d, padding_idx=PAD); nn.init.normal_(self.E.weight, std=0.1)
        self.b = nn.Embedding(NI + 1, 1, padding_idx=PAD); nn.init.zeros_(self.b.weight)
        with torch.no_grad():
            if V_init is not None:
                self.E.weight[:NI] = torch.from_numpy(V_init)
            self.E.weight[PAD].zero_()
        self.ty = nn.Embedding(4, d); nn.init.normal_(self.ty.weight, std=0.02)
        self.drop = nn.Dropout(DROP); self.d = d
        self.q = nn.Parameter(torch.randn(K, d) * 0.1)                             # K taste readouts per user
        self.kp, self.vp = nn.Linear(d, d), nn.Linear(d, d)
        self.kt, self.vt = nn.Linear(d, d), nn.Linear(d, d)                         # target attention (candidate -> tokens)
        self.ws = nn.Parameter(torch.tensor([3.0, -1.0]))                          # weights on v.m_click, v.m_skip
        self.scale = nn.Parameter(torch.tensor(3.0))
        hdim = 4 * d + 3
        self.mlp = nn.Sequential(nn.Linear(hdim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU()) if MLP else None
        self.mo = nn.Linear(64, 1) if MLP else None
        if SLATE:
            self.sl = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True)
            self.so = nn.Linear(64, 1); nn.init.zeros_(self.so.weight); nn.init.zeros_(self.so.bias)
        self.nc = nn.Sequential(nn.Linear(3 * d + 6, 64), nn.ReLU(), nn.Linear(64, 1))

    def item(self, x):
        v = self.E(x)
        return Fn.normalize(v, dim=-1) * (x != PAD)[..., None] if UNIT else v

    def forward(self, c, ti, tt, tmask, rep, logn):
        v = self.drop(self.item(c))                                                # (B, 10, d)
        z = self.drop(self.item(ti)) + self.ty(tt)                                 # (B, L, d) user tokens
        clk = (tt <= 1) & tmask; skp = (tt >= 2) & tmask
        mean = lambda m: (z * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        mc, ms = mean(clk), mean(skp)
        a = torch.einsum("kd,bld->bkl", self.q, self.kp(z)) / self.d ** 0.5
        a = a.masked_fill(~tmask[:, None, :], -1e9)
        u = torch.einsum("bkl,bld->bkd", torch.softmax(a, -1) * tmask.any(1)[:, None, None], self.vp(z))   # (B, K, d)
        dk = torch.einsum("bjd,bkd->bjk", v, u)
        U = self.scale * torch.logsumexp(dk, -1) + self.ws[0] * (v * mc[:, None]).sum(-1) + self.ws[1] * (v * ms[:, None]).sum(-1)
        if BIAS:
            U = U + self.b(c).squeeze(-1)
        if MLP:
            at = torch.einsum("bjd,bld->bjl", v, self.kt(z)) / self.d ** 0.5
            at = at.masked_fill(~tmask[:, None, :], -1e9)
            p = torch.einsum("bjl,bld->bjd", torch.softmax(at, -1) * tmask.any(1)[:, None, None], self.vt(z))
            h = self.mlp(torch.cat([v, p, v * p, v * mc[:, None], rep[..., None], logn[:, None, :2].expand(-1, 10, -1)], -1))
            U = U + self.mo(h).squeeze(-1)
            if SLATE:
                U = U + self.so(self.sl(h)).squeeze(-1)
        un = self.nc(torch.cat([mc, ms, u.mean(1), logn, torch.logsumexp(U, 1, keepdim=True).detach()], -1))
        return torch.cat([U, un], 1)


m = ChoiceNet(); E0 = m.E.weight.detach().clone(); log(f"parameters: {sum(p.numel() for p in m.parameters()):,}")
emb = [m.E.weight, m.b.weight]; rest = [p for n_, p in m.named_parameters() if n_ not in ("E.weight", "b.weight")]
opt = torch.optim.AdamW([{"params": rest, "weight_decay": 1e-4}, {"params": emb, "weight_decay": WD}], lr=LR)
lossf = nn.CrossEntropyLoss(); tt_ = lambda a: torch.from_numpy(np.ascontiguousarray(a))


def batch(e, Pc, Ps, loo):
    u = eu[e]
    ti = np.concatenate([Pc[0][u], Ps[0][u]], 1); te = np.concatenate([Pc[1][u], Ps[1][u]], 1)
    ty = np.concatenate([Pc[2][u], Ps[2][u]], 1); ts = np.concatenate([Pc[3][u], Ps[3][u]], 1)
    msk = ti != PAD
    if loo:
        msk &= te != e[:, None]                                                    # leave the event itself out
        # a later click or showing of a current candidate leaks the label (re-clicks and re-shows only follow a
        # click), and validation never has it: drop future tokens whose item is among the candidates
        msk &= ~((ts > ets[e][:, None]) & (ti[:, :, None] == C[e][:, None, :]).any(2))
        if not FUTURE:
            msk &= ts < ets[e][:, None]                                            # strictly causal: past tokens only
    own_c = has[e] & loo                                                           # LOO counts for the no-click head
    ne = n_ev_u[u] - loo; ncl = n_cl_u[u] - own_c
    logn = np.stack([np.log1p(ne), np.log1p(ncl), (ncl + 3 * 0.63) / (ne + 3), np.log1p(msk[:, :NC_CAP].sum(1)),
                     np.log1p(msk[:, NC_CAP:].sum(1))], 1).astype(np.float32)
    return tt_(C[e]), tt_(ti), tt_(ty), tt_(msk), tt_(REP[e]), tt_(logn)


def predict(ev, Pc, Ps, loo):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(ev), 4096):
            out.append(m(*batch(ev[i:i + 4096], Pc, Ps, loo)).numpy())
    m.train(); return np.concatenate(out)


def within(Sc, Yc):
    hs = Yc.max(1) == 1; Sx = Sc[hs]; sc = (Sx * Yc[hs]).sum(1)[:, None]
    return ((sc > Sx) + 0.5 * (sc == Sx)).sum(1) / 9 - 1 / 18


Pc_fix, Ps_fix = pack(isclk, NC_CAP, 123), pack(~isclk, NS_CAP, 124)              # fixed subsets for scoring
best = (-1, None, 0); steps = 0
for ep in range(EPOCHS):
    Pc, Ps = pack(isclk, NC_CAP, 1000 + ep), pack(~isclk, NS_CAP, 2000 + ep)        # fresh subsets each epoch
    perm = rng.permutation(tr); tot = 0.0; te0 = time.time()
    for i in range(0, len(perm), BS):
        e = perm[i:i + BS]
        bt = batch(e, Pc, Ps, True); loss = lossf(m(*bt), tt_(tgt[e]))
        if PRIOR > 0:
            idx = torch.unique(torch.cat([bt[0].ravel(), bt[1].ravel()])); idx = idx[idx != PAD]
            loss = loss + PRIOR * ((m.E.weight[idx] - E0[idx]) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        tot += loss.item() * len(e)
    Le = predict(es, Pc_fix, Ps_fix, True); w_es = within(Le[:, :10], Y[es]).mean()
    nll_es = float(-np.mean(Le[np.arange(len(es)), tgt[es]] - np.logaddexp.reduce(Le, 1)))
    log(f"epoch {ep + 1}: train loss {tot / len(perm):.4f}  early-stop NLL {nll_es:.4f} within {w_es:.4f}  ({time.time() - te0:.0f}s)")
    if w_es > best[0]:
        best = (w_es, {k_: v_.clone() for k_, v_ in m.state_dict().items()}, ep + 1)
    elif ep + 1 - best[2] >= 2:
        break
    for g in opt.param_groups:
        g["lr"] *= 0.8
m.load_state_dict(best[1]); log(f"best epoch {best[2]} (early-stop within {best[0]:.4f})")
L = predict(va, Pc_fix, Ps_fix, False); lp = L - np.logaddexp.reduce(L, 1, keepdims=True)
torch.save(m.state_dict(), f"{D}/cn_{TAG}.pt")
if FINAL:                                                                          # per-row log-probability, keyed by rowid
    np.savez(f"{D}/cn_ev_{TAG}.npz", rowid=Ev["r_rowid"][rowsV].ravel(), logp=lp[:, :10].ravel().astype(np.float32))
    log(f"wrote {D}/cn_ev_{TAG}.npz ({lp.shape[0]:,} eval events)")
    sys.exit(0)
np.save(f"{D}/cn_val_{TAG}.npy", L)

# ---------------------------------------------------------------- alone, and combined with the pipeline's LightGBM
pl = np.load(f"{D}/{PRE}pva_lgb.npy").reshape(-1, 10)
lg = np.log(np.clip(pl, 1e-7, 1 - 1e-7) / (1 - np.clip(pl, 1e-7, 1 - 1e-7)))
U = L[:, :10]; LP = lp[:, :10]
fold = rng.random(len(va)) < 0.5


def clogit(F, Yc):
    def nll(t):
        u = F @ t; u = u - u.max(1, keepdims=True); pr = np.exp(u); pr /= pr.sum(1, keepdims=True)
        return -np.log((pr * Yc).sum(1) + 1e-30).sum(), -np.einsum("nk,nkf->f", Yc - pr, F)
    return minimize(nll, np.r_[1.0, 0.0], jac=True, method="L-BFGS-B").x


hs = yva.max(1) == 1
Fw = np.stack([lg, U], 2); Sw = np.zeros_like(lg); ww = []
for f in (True, False):
    a, b = (fold == f) & hs, fold != f
    t = clogit(Fw[a], yva[a]); Sw[b] = Fw[b] @ t; ww.append(t[1] / t[0])
d_w = within(Sw, yva) - within(lg, yva)
Fg = np.stack([lg.ravel(), LP.ravel()], 1); Sg = np.zeros(lg.size); fr = np.repeat(fold, 10)
for f in (True, False):
    lr = LogisticRegression(C=1e3, max_iter=500).fit(Fg[fr == f], yva.ravel()[fr == f])
    Sg[fr != f] = lr.decision_function(Fg[fr != f])
Sg = Sg.reshape(-1, 10)
ne_ = len(va); bg = []
for _ in range(200):
    i = rng.integers(0, ne_, ne_)
    bg.append(roc_auc_score(yva[i].ravel(), Sg[i].ravel()) - roc_auc_score(yva[i].ravel(), lg[i].ravel()))
bw = d_w[rng.integers(0, len(d_w), (200, len(d_w)))].mean(1)
log(f"ChoiceNet alone: within {within(U, yva).mean():.4f}, global {roc_auc_score(yva.ravel(), LP.ravel()):.4f}  |  "
    f"LightGBM: within {within(lg, yva).mean():.4f}, global {roc_auc_score(yva.ravel(), lg.ravel()):.4f}")
log(f"LightGBM + ChoiceNet, within gain {d_w.mean():+.5f} [{np.percentile(bw, 2.5):+.5f}, {np.percentile(bw, 97.5):+.5f}] "
    f"(weight ratio {np.mean(ww):+.3f})")
log(f"LightGBM + ChoiceNet, global gain {np.mean(bg):+.5f} [{np.percentile(bg, 2.5):+.5f}, {np.percentile(bg, 97.5):+.5f}]")
