#!/usr/bin/env python3
"""Two-tower probe on round 1 (numpy; torch is not installable in this container).

  python phase2/probes/2026-11-14_twotower/twotower.py data/round-1/phase-2-round-1-input [--dim 16] [--epochs 6]

Model, per slate shown to user u: s_ui = b_i + <u, q_i>,  u = mean of p_h over the user's clicked items h (as-of),
P(i | slate) = exp(s_i) / (exp(c) + sum_j exp(s_j)) (c = no-click option). Trained with Adam on every slate of
6-7 Jan (fit), tested on the clicked slates of 8 Jan. Test histories = the user's clicks from the fit period only
(at serving, no feedback from inside the prediction window exists). Variants:
  bias   item tower = bias only (an MNL item appeal: should land near smoothed CTR)
  tower  bias + dot (the two-tower)
  dot    dot only (pure taste: compare with 12-dim SVD taste, within-slate AUC 0.551)
  shuf   tower, but at test every user gets ANOTHER user's history (control: taste signal must vanish)
Metrics on clicked test slates: within-slate AUC and slate_acc (random tie-break), paired vs smoothed CTR (prior 20,
counts from the fit period), SE = 1,000-resample user bootstrap.
"""
import argparse, json, os, sys
import numpy as np

CUT = 1736294400            # 2025-01-08 00:00 UTC
HL = 20


def load(d):
    ev = [json.loads(l) for l in open(os.path.join(d, "feedback.jsonl"))]
    ev.sort(key=lambda r: (r["timestamp"], r["event_id"]))
    items, users = {}, {}
    S, C, U, T = [], [], [], []
    for r in ev:
        disp = list(dict.fromkeys(r["displayed_items"]))[:3]
        S.append([items.setdefault(i, len(items)) for i in disp] + [-1] * (3 - len(disp)))
        c = r["clicked_item"]
        C.append(disp.index(c) if c in disp else -1)
        U.append(users.setdefault(r["user_id"], len(users)))
        T.append(r["timestamp"])
    return np.array(S), np.array(C), np.array(U), np.array(T), len(items), len(users)


def histories(S, C, U, T, cut_hist):
    """As-of history (last HL clicked items strictly before the event), clicks only from events < cut_hist."""
    H = np.full((len(S), HL), -1)
    run = {}
    for e in range(len(S)):
        h = run.get(U[e], [])
        if h:
            H[e, -len(h[-HL:]):] = h[-HL:]
        if C[e] >= 0 and T[e] < cut_hist:
            run.setdefault(U[e], []).append(S[e, C[e]])
    return H


class TwoTower:
    def __init__(self, n_items, dim, use_bias=True, use_dot=True, seed=0, l2=1e-4, lr=0.02):
        rng = np.random.default_rng(seed)
        self.b = np.zeros(n_items); self.c = np.zeros(1)
        self.P = 0.05 * rng.standard_normal((n_items, dim)); self.Q = 0.05 * rng.standard_normal((n_items, dim))
        self.use_bias, self.use_dot, self.l2, self.lr = use_bias, use_dot, l2, lr
        self.m = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params().items()}; self.t = 0

    def params(self):
        return {"b": self.b, "c": self.c, "P": self.P, "Q": self.Q}

    def user(self, H):
        m = H >= 0
        n = np.maximum(m.sum(1, keepdims=True), 1)
        return (self.P[np.where(m, H, 0)] * m[..., None]).sum(1) / n, m, n

    def scores(self, S, H):
        u, _, _ = self.user(H)
        s = np.zeros(S.shape)
        if self.use_bias:
            s = s + self.b[np.where(S >= 0, S, 0)]
        if self.use_dot:
            s = s + np.einsum("nd,nkd->nk", u, self.Q[np.where(S >= 0, S, 0)])
        return np.where(S >= 0, s, -np.inf)

    def step(self, S, C, H):
        u, hm, hn = self.user(H)
        s = self.scores(S, H)
        z = np.concatenate([np.repeat(self.c, len(S))[:, None], s], 1)
        z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        y = np.zeros_like(p); y[np.arange(len(S)), C + 1] = 1
        g = (p - y) / len(S)                      # dL/dz
        gs = g[:, 1:]; Si = np.where(S >= 0, S, 0); ok = S >= 0
        grads = {k: np.zeros_like(v) for k, v in self.params().items()}
        grads["c"][0] = g[:, 0].sum()
        if self.use_bias:
            np.add.at(grads["b"], Si[ok], gs[ok])
        if self.use_dot:
            np.add.at(grads["Q"], Si[ok], (gs[..., None] * u[:, None, :])[ok])
            gu = np.einsum("nk,nkd->nd", np.where(ok, gs, 0), self.Q[Si]) / hn
            np.add.at(grads["P"], np.where(hm, H, 0)[hm], np.repeat(gu, HL, 0).reshape(len(S), HL, -1)[hm])
        self.t += 1
        for k, w in self.params().items():
            gr = grads[k] + self.l2 * w
            self.m[k] = 0.9 * self.m[k] + 0.1 * gr; self.v[k] = 0.999 * self.v[k] + 0.001 * gr * gr
            w -= self.lr * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)
        return -np.log(p[np.arange(len(S)), C + 1] + 1e-12).mean()


def per_slate(score, S, C, rng):
    ok = S >= 0
    auc, acc = [], []
    for r in range(len(S)):
        k = np.flatnonzero(ok[r]); pos = score[r, C[r]]; neg = score[r, k[k != C[r]]]
        auc.append(((pos > neg) + 0.5 * (pos == neg)).mean())
        sr = score[r, k] + 1e-9 * rng.random(len(k)); acc.append(float(k[np.argmax(sr)] == C[r]))
    return np.array(auc), np.array(acc)


def boot(d, users, rng, B=1000):
    uu, inv = np.unique(users, return_inverse=True)
    su = np.bincount(inv, weights=d); nu = np.bincount(inv)
    draws = rng.integers(0, len(uu), (B, len(uu)))
    return d.mean(), (su[draws].sum(1) / nu[draws].sum(1)).std()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    S, C, U, T, ni, nu = load(a.data)
    tr = T < CUT; te = (T >= CUT) & (C >= 0) & ((S >= 0).sum(1) >= 2)
    H = histories(S, C, U, T, CUT)                # test histories: fit-period clicks only
    print(f"items {ni}, users {nu}; fit slates {tr.sum():,} (6-7 Jan), clicked test slates {te.sum():,} (8 Jan)")
    # smoothed CTR baseline, fit period only
    imp = np.bincount(S[tr][S[tr] >= 0], minlength=ni).astype(float)
    clk = np.bincount(S[tr & (C >= 0)][np.arange((tr & (C >= 0)).sum()), C[tr & (C >= 0)]], minlength=ni)
    g = clk.sum() / imp.sum(); ctr = (clk + 20 * g) / (imp + 20)
    Ste, Cte, Ute, Hte = S[te], C[te], U[te], H[te]
    rng = np.random.default_rng(a.seed)
    base_auc, base_acc = per_slate(np.where(Ste >= 0, ctr[np.where(Ste >= 0, Ste, 0)], -np.inf), Ste, Cte, rng)
    print(f"{'smoothed CTR':<14} slateAUC {base_auc.mean():.4f}  slate_acc {base_acc.mean():.4f}")
    itr = np.flatnonzero(tr)
    for name, ub, ud in (("bias", True, False), ("tower", True, True), ("dot", False, True)):
        m = TwoTower(ni, a.dim, ub, ud, seed=a.seed)
        for ep in range(a.epochs):
            o = rng.permutation(itr); L = []
            for k in range(0, len(o), 512):
                b = o[k:k + 512]; L.append(m.step(S[b], C[b], H[b]))
        variants = [(name, Hte)]
        if name == "tower":
            variants.append(("shuf", Hte[rng.permutation(len(Hte))]))
        for vn, Hv in variants:
            auc, acc = per_slate(m.scores(Ste, Hv), Ste, Cte, rng)
            da, sa = boot(auc - base_auc, Ute, rng); dc, sc = boot(acc - base_acc, Ute, rng)
            print(f"{vn:<14} slateAUC {auc.mean():.4f}  slate_acc {acc.mean():.4f}  | vs CTR: AUC {da:+.4f} +- {sa:.4f} "
                  f"(z {da / sa:+.1f}), acc {dc:+.4f} +- {sc:.4f} (z {dc / sc:+.1f})  [train loss {np.mean(L):.4f}]", flush=True)


if __name__ == "__main__":
    main()
