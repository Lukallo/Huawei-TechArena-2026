#!/usr/bin/env python3
"""Two-pass item vectors for Phase 2 (Phase 1 recipe): SVD init -> within-slate softmax fine-tune -> centre + top-8
PCA + unit length (the sphere). Quick laptop check, not wired into lane A.

  python phase2/offer/two_pass.py HISTORY_PARQUET [--k 14] [--epochs 8] [--sph 8] [--holdout 0.2] [--out vecs.npz]

HISTORY_PARQUET = prepare.py's market history (event_id, user_id, item_id, timestamp, clicked; dense int ids):
  python venue/solution/prepare.py venue_data/round-1/<input dir> /tmp/m1 /tmp/x1   ->  /tmp/m1/history.parquet
Prints the spectrum (step 0) and, on the held-out last part of the events, for each vector set:
  slate_acc  share of held-out clicked events where the clicked item has the top score in its slate
  hit@1/@10  share where the clicked item is the user's top-1 / top-10 over ALL items (closer to "what to offer")
"""
import argparse
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.sparse.linalg import svds

F32 = np.float32
HL = 20  # history = the user's last 20 clicks before the event (Phase 1)


def unit(V):
    return (V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)).astype(F32)


def svd_vectors(u, i, n_users, n_items, k, row_pow=0.4, col_pow=0.35):
    """Pass 1 (Phase 1 build_ft.py): value 1 + log(count), rows ^-0.4, columns ^-0.35, V = Vt.T * sqrt(s)."""
    X = sp.csr_matrix((np.ones(len(u)), (u, i)), shape=(n_users, n_items))
    X.sum_duplicates()
    X.data = 1.0 + np.log(X.data)
    rn = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1 / np.power(np.maximum(rn, 1), row_pow)) @ X
    cn = np.asarray(X.sum(0)).ravel()
    X = X @ sp.diags(1 / np.power(np.maximum(cn, 1e-9), col_pow))
    _, s, vt = svds(X.astype(np.float64), k=k, random_state=0)
    o = np.argsort(-s)
    s, vt = s[o], vt[o]
    return unit(vt.T * np.sqrt(s)), s


def scatter(idx, vals, n):
    out = np.zeros((n, vals.shape[1]), F32)
    for d in range(vals.shape[1]):
        out[:, d] = np.bincount(idx, weights=vals[:, d], minlength=n)
    return out


def finetune(V0, cand, cpos, H, epochs=8, batch=None, lr=0.003, reg=1e-4, scale=3.0, seed=0):
    """Pass 2 (Phase 1 softmax_ft.py): score(u, j) = mean(V[last-20 clicks]) . V[j] + b[j], softmax over the slate,
    trained on clicked events only. cand (n, S) padded with -1 (Phase 2 slates vary in size), cpos = clicked column."""
    rng = np.random.default_rng(seed)
    V = (V0 * scale).astype(F32).copy()
    b = np.zeros(len(V), F32)
    m = [np.zeros_like(V), np.zeros_like(b)]
    v = [np.zeros_like(V), np.zeros_like(b)]
    t, n, NI = 0, len(cand), len(V)
    batch = batch or int(min(20_000, max(512, n // 100)))  # Phase 1 used 20k on millions of events; small rounds need ~100 steps/epoch
    print(f"  fine-tune: {n:,} events, batch {batch:,} ({-(-n // batch)} steps per epoch)")
    for ep in range(epochs):
        tot, order = 0.0, rng.permutation(n)
        for s0 in range(0, n, batch):
            r = order[s0:s0 + batch]
            C, h, B = cand[r], H[r], len(r)
            okc, okh = C >= 0, h >= 0
            cnt = np.maximum(okh.sum(1, keepdims=True), 1).astype(F32)
            q = (V[np.maximum(h, 0)] * okh[..., None]).sum(1) / cnt
            Vc = V[np.maximum(C, 0)]
            z = np.einsum("bd,bkd->bk", q, Vc) + b[np.maximum(C, 0)]
            z = np.where(okc, z, -1e9)
            z -= z.max(1, keepdims=True)
            p = np.exp(z) * okc
            p /= p.sum(1, keepdims=True)
            tot -= np.log(p[np.arange(B), cpos[r]] + 1e-9).sum()
            g = p.copy()
            g[np.arange(B), cpos[r]] -= 1
            g = (g * okc / B).astype(F32)
            gq = np.einsum("bk,bkd->bd", g, Vc)
            Cf, gf = C[okc], (g[..., None] * q[:, None, :])[okc]
            gV = scatter(Cf, gf, NI)
            hh = h[okh]
            gV += scatter(hh, np.repeat(gq / cnt, okh.sum(1), axis=0), NI)
            touched = np.bincount(np.concatenate([Cf, hh]), minlength=NI)[:, None]
            gV += (reg / B) * V * touched
            gb = np.bincount(Cf, weights=g[okc], minlength=NI).astype(F32)
            t += 1
            for j, (P, G) in enumerate(((V, gV), (b, gb))):        # Adam
                m[j] = 0.9 * m[j] + 0.1 * G
                v[j] = 0.999 * v[j] + 0.001 * G * G
                P -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
        print(f"  fine-tune epoch {ep + 1}/{epochs}: loss {tot / n:.4f}", flush=True)
    return V, b


def sphere(Vf, d=8):
    """Pass 3 (Phase 1 pipeline SPH): centre, top-d principal components, unit length (x3 as in Phase 1)."""
    Vc = Vf - Vf.mean(0)
    _, s, W = np.linalg.svd(Vc, full_matrices=False)
    return unit(Vc @ W[:d].T) * 3.0, s


def histories(ev_user, ev_ts, cu, ct, ci):
    """(n_events, HL) last HL clicked items of the event's user strictly before the event's time (-1 padded)."""
    o = np.lexsort((ct, cu))
    cu, ct, ci = cu[o], ct[o], ci[o]
    H = np.full((len(ev_user), HL), -1, np.int64)
    starts = np.searchsorted(cu, ev_user, "left")
    for e in range(len(ev_user)):
        a = starts[e]
        b = a + np.searchsorted(ct[a:np.searchsorted(cu, ev_user[e], "right")], ev_ts[e], "left")
        k = ci[max(a, b - HL):b]
        H[e, HL - len(k):] = k
    return H


def evaluate(V, b, cand, cpos, H, name):
    okh = H >= 0
    has = okh.any(1)
    q = (V[np.maximum(H, 0)] * okh[..., None]).sum(1) / np.maximum(okh.sum(1, keepdims=True), 1)
    bb = np.zeros(len(V), F32) if b is None else b
    okc = cand >= 0
    z = np.where(okc, np.einsum("nd,nkd->nk", q, V[np.maximum(cand, 0)]) + bb[np.maximum(cand, 0)], -1e9)
    acc = (z.argmax(1) == cpos)[has].mean()
    clicked = cand[np.arange(len(cand)), cpos]
    full = q[has] @ V.T + bb[None, :]
    rank = (full > full[np.arange(has.sum()), clicked[has]][:, None]).sum(1)
    print(f"{name:<22} slate_acc {acc:.4f}   hit@1 {(rank < 1).mean():.4f}   hit@10 {(rank < 10).mean():.4f}"
          f"   (n={has.sum():,} held-out clicked events with history)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("history")
    ap.add_argument("--k", type=int, default=14)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--sph", type=int, default=8)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    h = pl.read_parquet(a.history)
    u, i, ts, y, e = (h[c].to_numpy() for c in ("user_id", "item_id", "timestamp", "clicked", "event_id"))
    n_users, n_items = int(u.max()) + 1, int(i.max()) + 1
    ev = h.group_by("event_id", maintain_order=True).agg(
        pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("item_id"), pl.col("clicked"))
    ev = ev.filter(pl.col("clicked").list.sum() > 0)                 # clicked events only (Phase 1 fine-tune)
    S = int(ev["item_id"].list.len().max())
    cand = np.full((ev.height, S), -1, np.int64)
    cpos = np.zeros(ev.height, np.int64)
    for r, (its, cl) in enumerate(zip(ev["item_id"].to_list(), ev["clicked"].to_list())):
        cand[r, :len(its)] = its
        cpos[r] = int(np.argmax(cl))
    eu, et = ev["user_id"].to_numpy(), ev["timestamp"].to_numpy()
    t_cut = np.quantile(et, 1 - a.holdout)
    fit, hold = et < t_cut, et >= t_cut
    c = (y == 1) & (ts < t_cut)
    cu, ci, ct = u[c], i[c], ts[c]
    print(f"data: {len(np.unique(e)):,} events ({ev.height:,} with a click), {n_users:,} users, {n_items:,} items, "
          f"slates up to {S}; clicks per item median {np.median(np.bincount(ci, minlength=n_items)):.0f}; "
          f"fit {fit.sum():,} / held-out {hold.sum():,} clicked events")
    H = histories(eu, et, cu, ct, ci)

    V12, _ = svd_vectors(cu, ci, n_users, n_items, 12, 0.5, 0.5)
    Vk, s_svd = svd_vectors(cu, ci, n_users, n_items, a.k)
    print("step 0, SVD strength (look for a drop after component 8):", np.round(s_svd / s_svd[0], 3))
    Vf, bf = finetune(Vk, cand[fit], cpos[fit], H[fit], epochs=a.epochs, batch=a.batch or None)
    Vs, s_ft = sphere(Vf, a.sph)
    print("step 3, fine-tuned PCA strength (look for a drop after component 8):", np.round(s_ft / s_ft[0], 3))

    evaluate(V12, None, cand[hold], cpos[hold], H[hold], "lane A now (SVD 12)")
    evaluate(Vk, None, cand[hold], cpos[hold], H[hold], f"pass 1 (SVD {a.k})")
    evaluate(Vf, bf, cand[hold], cpos[hold], H[hold], "pass 2 (fine-tuned)")
    evaluate(Vs, None, cand[hold], cpos[hold], H[hold], f"pass 3 (sphere {a.sph})")
    if a.out:
        np.savez(a.out, V_svd=Vk, V_ft=Vf, b_ft=bf, V_sph=Vs)
        print("saved", a.out)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
