#!/usr/bin/env python3
"""Are slates a mixture of sources, one of which is taste-aware? (issue #23, PROBE_TRANSFORMER section 23)

The event theme says "multiple agents compete for attention". If some slots are filled by an agent that knows the
user's taste, shown items would have more mass at high taste cosine than chance, even when the slate mean looks
random (the earlier centroid tests). User taste = skip-aware Rocchio on the day-4 sphere, from data before day 4;
shown items = candidates of events on days 4-7, excluding re-shows of the user's history. Null = the same users with
10 items drawn by impression frequency, and the same users with their slates shuffled to other users (keeps
popularity and slate structure, breaks the user link).

  python source_mix_test.py
"""
import numpy as np

DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY; F32 = np.float32
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
T = np.load("data/train.npz"); NI = int(np.load("data/meta.npz")["n_items"]); NU = int(np.load("data/meta.npz")["n_users"])
Vf = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0)
V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(F32)
ets = T["e_ts"]; eu = T["e_user"]; rows = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
C = T["r_item"][rows]; Y = T["r_click"][rows]
hu = eu[np.repeat(np.arange(len(ets)), np.diff(T["h_off"]))]
key = np.unique((hu.astype(np.int64) * NI + T["h_item"]) * 2**21 + (T["h_ts"] - T["h_ts"].min()) // 60)
lu = (key // 2**21) // NI; li = (key // 2**21) % NI; lt = (key % 2**21) * 60 + T["h_ts"].min(); k = lt < c
lu, li = lu[k], li[k]
pre = ets < c; m = pre[:, None] & (Y == 0); su = np.repeat(eu[:, None], 10, 1)[m]; si = C[m]
nc = np.bincount(lu, minlength=NU)[:, None]; ns = np.bincount(su, minlength=NU)[:, None]
Qa = np.zeros((NU, 8), F32); np.add.at(Qa, lu, V[li]); Qb = np.zeros((NU, 8), F32); np.add.at(Qb, su, V[si])
U = unit(Qa / np.maximum(nc, 1) - 0.8 * (ns / (ns + 50)) * Qb / np.maximum(ns, 1))
post = np.where(~pre)[0]; post = post[nc[eu[post], 0] >= 5]                          # users with taste evidence
H = set((lu * NI + li).tolist())
Cp = C[post]; up = eu[post]
rep = np.isin(up[:, None].astype(np.int64) * NI + Cp, np.fromiter(H, np.int64))
cos_real = np.einsum("ed,ekd->ek", U[up], V[Cp])
rng = np.random.default_rng(0)
imp = np.bincount(T["r_item"], minlength=NI).astype(float)
Cn = rng.choice(NI, size=Cp.shape, p=imp / imp.sum()); cos_null = np.einsum("ed,ekd->ek", U[up], V[Cn])
Cs = Cp[rng.permutation(len(Cp))]; cos_shuf = np.einsum("ed,ekd->ek", U[up], V[Cs])
a, b, s = cos_real[~rep], cos_null.ravel(), cos_shuf.ravel()
print(f"{len(post):,} events (days 4-7, users with >= 5 clicks before day 4); re-shows excluded: {rep.mean():.4f} of slots")
print(f"mean cosine: shown {a.mean():+.4f}   popularity-drawn {b.mean():+.4f}   other users' slates {s.mean():+.4f}")
for t in (0.3, 0.5, 0.6, 0.7, 0.8):
    print(f"  share above {t}: shown {np.mean(a > t):.4f}   popularity-drawn {np.mean(b > t):.4f}   shuffled {np.mean(s > t):.4f}"
          f"   ratio shown/shuffled {np.mean(a > t) / max(np.mean(s > t), 1e-9):.3f}")
mx_r = np.where(rep, -9, cos_real).max(1); mx_s = cos_shuf.max(1)
print(f"best-matching item per slate: shown {np.mean(mx_r):.4f} vs shuffled {np.mean(mx_s):.4f}")
