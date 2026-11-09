#!/usr/bin/env python3
"""J40g (box/QUEUE.md): Q14 SGNS item2vec column block, generalised to any cutoff c (copied read-only from
origin/adarsh-p-p-pushed-that:r6b_q14_sgns.py, which hard-codes C4). Plus arm L4 (magpie): the within-slate SKIPPED
items of each pre-cutoff clicked event as extra negatives for that event's recent history items (signed SGNS).

Leak: sequences = history entries with h_ts < c (train + eval histories, unique (u, i, t)) + logged train clicks with
e_ts < c not already seen as a history entry within +-1 day (Adarsh's dedupe rule); L4 uses only events with e_ts < c.
Per-row columns use only the embedding at the row's cutoff + the row's own history.
Recipe (Adarsh's probe-chosen): D=16, dynamic window 5, 8 negatives unigram^0.75, subsampling t=1e-4, SparseAdam
lr 0.01 (constant half, linear decay to 10%), batch 8192, EPOCHS (default 30).

  STEP=train CUT=<unix ts> ARM=sg16|sg16l4 [EPOCHS=30] [N_THREADS=4] python box/q14_sgns_c.py
      -> box/work/q14/emb_{ARM}_c{CUT}.npz (Win, Wout, cnt)
  STEP=assemble ARM=sg16|sg16l4 [MODE=val] [CACHE=box/work/k24] python box/q14_sgns_c.py
      -> box/work/q14/{ARM}_val.npz in the box/box3_g5_extra.py layout (Ftr/Ate/names/Rtr/Rte/mode/cuts);
         train block d as of c_d = T0 + d days, test rows (v_Rva) as of C4.
"""
import os
import time

import numpy as np
import torch

T0, DAY = 1737331200, 86400
NI = 50000
F32 = np.float32
W = "box/work/q14"
t00 = time.time(); say = lambda *a: print(f"[{time.time() - t00:6.0f}s]", *a, flush=True)


def sequences(T, E, c):
    hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
    hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]]
    m = ht < c; hu, hi, ht = hu[m], hi[m], ht[m]
    rc = (T["r_click"] == 1) & (T["e_ts"][T["r_ev"]] < c)
    cu = T["r_user"][rc].astype(np.int64); ci = T["r_item"][rc].astype(np.int64); ct = T["e_ts"][T["r_ev"][rc]]
    # history entries first: dedupe exact (u, i, t); logged clicks are added only if (u, i) has no history entry
    # within 1 day (the same click seen through a later history)
    k = np.unique(np.stack([hu, hi, ht], 1), axis=0)
    hk = set(zip(k[:, 0].tolist(), k[:, 1].tolist(), (k[:, 2] // DAY).tolist()))
    add = np.array([not ((a, b, t // DAY) in hk or (a, b, t // DAY - 1) in hk or (a, b, t // DAY + 1) in hk)
                    for a, b, t in zip(cu.tolist(), ci.tolist(), ct.tolist())], bool)
    say(f"c={c}: history clicks < c (unique) {len(k):,}; logged clicks < c {len(cu):,}, new {add.sum():,}")
    U = np.r_[k[:, 0], cu[add]]; I = np.r_[k[:, 1], ci[add]]; Ts = np.r_[k[:, 2], ct[add]]
    o = np.lexsort((Ts, U)); U, I = U[o], I[o]
    starts = np.r_[0, np.flatnonzero(np.diff(U)) + 1, len(U)]
    return I, starts


def l4_data(T, c, nctx=5):
    """Pre-c clicked events: (ctx items = last <= nctx history items of the event, skipped items of the slate)."""
    blk_ev = T["r_ev"][::10]; assert (T["r_ev"].reshape(-1, 10) == blk_ev[:, None]).all()   # 10-row slates
    blk_clk = T["r_click"].reshape(-1, 10).sum(1) > 0
    b = np.flatnonzero(blk_clk & (T["e_ts"][blk_ev] < c)); evs = blk_ev[b]
    lo, hi = T["h_off"][evs], T["h_off"][evs + 1]; L = hi - lo
    keep = L > 0; b, evs, lo, hi, L = b[keep], evs[keep], lo[keep], hi[keep], L[keep]
    rows = b[:, None] * 10 + np.arange(10)[None]
    sk = np.where(T["r_click"][rows] == 0, T["r_item"][rows], -1).astype(np.int64)    # (n, 10), -1 at the click
    ctx = np.full((len(evs), nctx), -1, np.int64)
    for j in range(nctx):
        m = L > j; ctx[m, j] = T["h_item"][hi[m] - 1 - j]
    say(f"L4 c={c}: clicked pre-c events with history {len(evs):,}")
    return ctx, np.minimum(L, nctx), sk


def l4_epoch(ctx, nc, sk, rng):
    """One (random recent history item, skipped item) pair per skipped slot."""
    n = len(ctx); j = (rng.random((n, 10)) * nc[:, None]).astype(np.int64)
    cc = ctx[np.arange(n)[:, None], j]; m = sk >= 0
    c, x = cc[m], sk[m]; p = rng.permutation(len(c))
    return c[p], x[p]


def pairs_epoch(I, starts, keep_p, rng, win=5):
    keep = rng.random(len(I)) < keep_p[I]
    seq_id = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    I2, sid = I[keep], seq_id[keep]
    out_c, out_x = [], []
    b = rng.integers(1, win + 1, len(I2))  # dynamic window per centre token
    for off in range(1, win + 1):
        ok = (sid[off:] == sid[:-off])
        for c_, x_, bb in ((I2[off:], I2[:-off], b[off:]), (I2[:-off], I2[off:], b[:-off])):
            m = ok & (bb >= off)
            out_c.append(c_[m]); out_x.append(x_[m])
    c = np.concatenate(out_c); x = np.concatenate(out_x); p = rng.permutation(len(c))
    return c[p], x[p]


def train_sgns(I, starts, D, epochs, seed=0, neg=8, bs=8192, lr0=0.01, L4=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    cnt = np.bincount(I, minlength=NI).astype(np.float64)
    f = cnt / cnt.sum(); t = 1e-4
    keep_p = np.where(cnt > 0, np.minimum(1.0, np.sqrt(t / np.maximum(f, 1e-12)) + t / np.maximum(f, 1e-12)), 0)
    noise = torch.tensor(cnt ** 0.75 / (cnt ** 0.75).sum())
    Win = torch.nn.Embedding(NI, D, sparse=True); Wout = torch.nn.Embedding(NI, D, sparse=True)
    torch.nn.init.normal_(Win.weight, std=0.1); torch.nn.init.normal_(Wout.weight, std=0.1)
    opt = torch.optim.SparseAdam(list(Win.parameters()) + list(Wout.parameters()), lr=lr0)
    est = None; step = 0
    for ep in range(epochs):
        c, x = pairs_epoch(I, starts, keep_p, rng)
        nb = (len(c) + bs - 1) // bs
        if L4 is not None:   # spread the epoch's L4 pairs evenly over the SGNS batches
            lc, lx = l4_epoch(*L4, rng); lb = (len(lc) + nb - 1) // nb
        if est is None:
            est = nb * epochs
        tl = tl4 = 0.0; t0 = time.time()
        for bi, s in enumerate(range(0, len(c), bs)):
            cc = torch.from_numpy(c[s:s + bs]); xx = torch.from_numpy(x[s:s + bs])
            ng = torch.multinomial(noise, len(cc) * neg, replacement=True).view(len(cc), neg)
            vi = Win(cc); vo = Wout(xx); vn = Wout(ng)
            pos = torch.nn.functional.logsigmoid((vi * vo).sum(1))
            nn_ = torch.nn.functional.logsigmoid(-(vn @ vi.unsqueeze(2)).squeeze(2)).sum(1)
            loss = -(pos + nn_).mean()
            if L4 is not None and bi * lb < len(lc):
                a = torch.from_numpy(lc[bi * lb:(bi + 1) * lb]); b = torch.from_numpy(lx[bi * lb:(bi + 1) * lb])
                l4 = -torch.nn.functional.logsigmoid(-(Win(a) * Wout(b)).sum(1)).mean()
                loss = loss + l4 * (len(a) / len(cc)); tl4 += float(l4.detach()) * len(a)
            for g in opt.param_groups:  # constant for the first half, then linear decay to 10%
                g["lr"] = lr0 * min(1.0, max(0.1, 2 * (1 - step / est)))
            opt.zero_grad(); loss.backward(); opt.step(); step += 1; tl += float(loss.detach()) * len(cc)
        msg = f"  D={D} epoch {ep}: pairs {len(c):,} loss {tl / len(c):.4f}"
        if L4 is not None:
            msg += f" l4 pairs {len(lc):,} l4 loss {tl4 / max(len(lc), 1):.4f}"
        say(msg + f" ({time.time() - t0:.0f}s)")
    return Win.weight.detach().numpy().astype(F32), Wout.weight.detach().numpy().astype(F32), cnt


def row_feats(S, R, Win, Wout, cnt, tag):
    ev = S["r_ev"][R]; it = S["r_item"][R].astype(np.int64)
    off = S["h_off"]; lo, hi = off[ev], off[ev + 1]; L = hi - lo
    unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
    Un = unit(Win); seen = cnt > 0
    Lmax = 20
    idx = np.full((len(R), Lmax), -1, np.int64)
    for j in range(Lmax):
        m = L > j; idx[m, j] = S["h_item"][hi[m] - 1 - j]  # j = 0 is the most recent click
    valid = idx >= 0
    valid &= seen[np.where(valid, idx, 0)]
    D = Win.shape[1]
    ci = Un[it]; co = Wout[it]
    out = {}
    num = np.zeros((len(R), D), F32); nraw = np.zeros((len(R), D), F32)
    mx = np.full(len(R), -2.0, F32); l3 = np.zeros(len(R), F32); n3 = np.zeros(len(R), F32)
    for j in range(Lmax):
        m = valid[:, j]; h = idx[m, j]
        num[m] += Un[h]; nraw[m] += Win[h]
        cs = (Un[h] * ci[m]).sum(1); mx[m] = np.maximum(mx[m], cs)
        if j < 3:
            l3[m] += cs; n3[m] += 1
    nv = valid.sum(1); has = (nv > 0) & seen[it]
    nan = lambda a: np.where(has, a, np.nan).astype(F32)
    out[f"{tag}_cos"] = nan((unit(num) * ci).sum(1))
    out[f"{tag}_max"] = nan(mx)
    out[f"{tag}_l3"] = nan(l3 / np.maximum(n3, 1))
    out[f"{tag}_io"] = nan((nraw / np.maximum(nv, 1)[:, None] * co).sum(1))
    first = np.argmax(valid, 1); hl = idx[np.arange(len(R)), first]
    out[f"{tag}_iolast"] = nan((Win[np.where(has, hl, 0)] * co).sum(1))
    for k in list(out):
        V = out[k].reshape(-1, 10)
        with np.errstate(invalid="ignore"):
            mxv = np.max(np.where(np.isnan(V), -np.inf, V), 1, keepdims=True)
            out[k + "_dmax"] = np.where(np.isfinite(mxv), V - mxv, np.nan).ravel().astype(F32)
    return out


if __name__ == "__main__":
    STEP = os.environ.get("STEP", "train"); ARM = os.environ.get("ARM", "sg16"); assert ARM in ("sg16", "sg16l4")
    os.makedirs(W, exist_ok=True)
    T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
    if STEP == "train":
        c = int(os.environ["CUT"]); ep = int(os.environ.get("EPOCHS", 30))
        torch.set_num_threads(int(os.environ.get("N_THREADS", 4)))
        I, starts = sequences(T, E, c)
        say(f"users with sequences {len(starts) - 1:,}; tokens {len(I):,}; items {len(np.unique(I)):,}")
        L4 = l4_data(T, c) if ARM == "sg16l4" else None
        Win, Wout, cnt = train_sgns(I, starts, 16, ep, L4=L4)
        out = f"{W}/emb_{ARM}_c{c}.npz"; np.savez(out + ".tmp.npz", Win=Win, Wout=Wout, cnt=cnt, epochs=ep)
        os.replace(out + ".tmp.npz", out); say(f"EMB_OK {out}")
    else:
        CACHE = os.environ.get("CACHE", "box/work/k24"); VD = 4; NTR = VD - 1; C4 = T0 + VD * DAY
        Rtr = np.load(f"{CACHE}/v_Rtr.npy").astype(np.int64); Rte = np.load(f"{CACHE}/v_Rva.npy").astype(np.int64)
        ets = T["e_ts"][T["r_ev"]][Rtr]
        blk = np.zeros(len(Rtr), int); st = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
        for b, s in enumerate(st):
            blk[s:] = b + 1
        assert np.unique(blk).tolist() == list(range(1, NTR + 1)) and (st % 10 == 0).all(), "cache blocks"

        def cols(c, rows):
            assert (T["e_ts"][T["r_ev"][rows]] >= c).all(), "a target event lies before its cutoff"
            z = np.load(f"{W}/emb_{ARM}_c{c}.npz")
            return row_feats(T, rows, z["Win"], z["Wout"], z["cnt"], ARM)

        NAMES = None; Ftr = None
        for d in range(1, NTR + 1):
            m = np.flatnonzero(blk == d); F = cols(T0 + d * DAY, Rtr[m])
            if NAMES is None:
                NAMES = list(F); Ftr = np.zeros((len(Rtr), len(NAMES)), F32)
            Ftr[m] = np.column_stack([F[n] for n in NAMES]); say(f"  block {d}: {len(m):,} rows")
        F = cols(C4, Rte); Ate = np.column_stack([F[n] for n in NAMES]).astype(F32)
        for j, n in enumerate(NAMES):
            say(f"  {n:20s} train nan {np.isnan(Ftr[:, j]).mean():.3f} mean {np.nanmean(Ftr[:, j]):+.4f} | "
                f"test nan {np.isnan(Ate[:, j]).mean():.3f} mean {np.nanmean(Ate[:, j]):+.4f}")
        OUT = f"{W}/{ARM}_val.npz"; tmp = OUT + ".tmp.npz"
        np.savez(tmp, Ftr=Ftr, Ate=Ate, names=np.array(NAMES), Rtr=Rtr, Rte=Rte, mode="val",
                 cuts=np.array([T0 + d * DAY for d in range(1, NTR + 2)], np.int64))
        os.replace(tmp, OUT); say(f"Q14X_OK wrote {OUT}: {NAMES}")
