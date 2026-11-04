#!/usr/bin/env python3
"""vincent: independent within-slate interaction columns (label-free, everything < cut).
Taste sources built here from scratch (independent of R25 / joint-b14 / sphfit):
  svd24 : BM25-weighted user x item click matrix (train clicks < cut + visible history keys < cut), truncated SVD k=24,
          taste = cos(U_user, V_item) with U = left factors * s, V = right factors (both L2-normalised)
  ppmi16: item-item PPMI (user co-click) -> SVD k=16 item embeddings; user = Rocchio mean of clicked-item embeddings; cos
  svd8  : as svd24 with k=8
Evidence / item stats: uev (log1p user events < cut), uclk (log1p user train clicks < cut), ukeys (log1p distinct click keys
incl. history), hlen (log1p this event's visible history length), unc (log1p no-click events < cut), udays (distinct active
days < cut), urec (log1p hours since the user's last event < cut), pop, shows, ctr (beta m 50), iage, irec.
Output: vin/feat_{va,ev}.npz with raw columns (row order: va = pool va_rowidx, ev = eval.npz rows).
  SIDE=val|ev python box/vincent_ixfeat.py
"""
import os
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

NI = 50000; SIDE = os.environ.get("SIDE", "val"); os.makedirs("vin", exist_ok=True)
T = np.load("data/train.npz"); EV = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ts = T["e_ts"][T["r_ev"]]
if SIDE == "val":
    cut = 1737676800; R = Z["va_rowidx"]; D = T
    users, items, evs = T["r_user"][R].astype(np.int64), T["r_item"][R].astype(np.int64), T["r_ev"][R]
elif SIDE == "d6":
    cut = 1737849600; R = np.load("vin/dl/magpie_d6_rows.npy"); D = T
    users, items, evs = T["r_user"][R].astype(np.int64), T["r_item"][R].astype(np.int64), T["r_ev"][R]
else:
    cut = 1737936000; D = EV
    users, items, evs = EV["r_user"].astype(np.int64), EV["r_item"].astype(np.int64), EV["r_ev"]
ets = D["e_ts"][evs].astype(float); assert ets.min() >= cut
NU = 54456
pre = r_ts < cut; ri = T["r_item"].astype(np.int64); clk = T["r_click"].astype(bool) & pre
nclk = np.bincount(ri[clk], minlength=NI).astype(float); nshow = np.bincount(ri[pre], minlength=NI).astype(float)
g0 = nclk.sum() / nshow.sum(); ctr = (nclk + 50 * g0) / (nshow + 50)
first = np.full(NI, np.inf); np.minimum.at(first, ri[pre], r_ts[pre].astype(float))
lastc = np.full(NI, -np.inf); np.maximum.at(lastc, ri[clk], r_ts[clk].astype(float))
cu = [T["r_user"][clk].astype(np.int64)]; ci = [ri[clk]]
for S in (T, EV):
    hu = np.repeat(S["e_user"].astype(np.int64), np.diff(S["h_off"])); mk = S["h_ts"] < cut
    cu.append(hu[mk]); ci.append(S["h_item"][mk].astype(np.int64))
key = np.unique(np.concatenate(cu) * NI + np.concatenate(ci)); ku, kit = key // NI, key % NI

# --- taste sources
def bm25_svd(k):
    df = np.bincount(kit, minlength=NI).astype(float); idf = np.log((NU - df + 0.5) / (df + 0.5) + 1)
    dl = np.bincount(ku, minlength=NU).astype(float); avg = dl[dl > 0].mean(); k1, b = 1.2, 0.75
    w = idf[kit] * (k1 + 1) / (1 + k1 * (1 - b + b * dl[ku] / avg))
    X = csr_matrix((w, (ku, kit)), shape=(NU, NI))
    u, s, vt = svds(X, k=k, random_state=0)
    U = u * s; V = vt.T.copy()
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12; V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    if os.environ.get('SLATE'): np.save(f'vin/V_svd{k}_{SIDE}.npy', V.astype(np.float32))
    return (U[users] * V[items]).sum(1)

def ppmi_svd(k):
    X = csr_matrix((np.ones(len(key)), (ku, kit)), shape=(NU, NI))
    C = (X.T @ X).tocoo(); m = C.row != C.col
    r, c, v = C.row[m], C.col[m], C.data[m].astype(float)
    tot = v.sum(); rs = np.bincount(r, weights=v, minlength=NI); cs = np.bincount(c, weights=v, minlength=NI) ** 0.75
    pm = np.log(v * cs.sum() / (rs[r] * cs[c] + 1e-12) + 1e-12 ) ; keep = pm > 0
    P = csr_matrix((pm[keep], (r[keep], c[keep])), shape=(NI, NI))
    u, s, vt = svds(P, k=k, random_state=0); E = u * np.sqrt(s)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    if os.environ.get('SLATE'): np.save(f'vin/V_ppmi{k}_{SIDE}.npy', E.astype(np.float32))
    Uu = np.zeros((NU, k)); np.add.at(Uu, ku, E[kit]); Uu /= np.linalg.norm(Uu, axis=1, keepdims=True) + 1e-12
    return (Uu[users] * E[items]).sum(1)

if os.environ.get("MORE"):
    F = {f"t_svd{k}": bm25_svd(k) for k in (16, 32, 48)}; F.update({f"t_ppmi{k}": ppmi_svd(k) for k in (8, 32)})
else:
    F = {"t_svd24": bm25_svd(24), "t_svd8": bm25_svd(8), "t_ppmi16": ppmi_svd(16)}
if os.environ.get("SLATE"): raise SystemExit
print("taste built", list(F), flush=True)

# --- user evidence
emk = T["e_ts"] < cut; eu = T["e_user"].astype(np.int64)
uev = np.bincount(eu[emk], minlength=NU).astype(float)
uclk = np.bincount(T["r_user"][clk].astype(np.int64), minlength=NU).astype(float)
evclk = np.bincount(T["r_ev"][clk], minlength=len(T["e_ts"])) > 0
unc = np.bincount(eu[emk & ~evclk], minlength=NU).astype(float)
ukeys = np.bincount(ku, minlength=NU).astype(float)
day = (T["e_ts"] // 86400).astype(np.int64); dk = np.unique(eu[emk] * 1000 + day[emk] % 1000)
udays = np.bincount(dk // 1000, minlength=NU).astype(float)
ulast = np.full(NU, -np.inf); np.maximum.at(ulast, eu[emk], T["e_ts"][emk].astype(float))
hlen = np.diff(D["h_off"])[evs].astype(float)
lt = np.where(np.isfinite(ulast[users]), ulast[users], cut - 7 * 86400)
rc48 = clk & (r_ts >= cut - 48 * 3600); n48 = np.bincount(ri[rc48], minlength=NI).astype(float)
s48 = np.bincount(ri[pre & (r_ts >= cut - 48 * 3600)], minlength=NI).astype(float)
F.update({"pop48": np.log1p(n48[items]), "shows48": np.log1p(s48[items])})
if os.environ.get("MORE"):
    np.savez(f"vin/feat2_{ {'val': 'va', 'd6': 'd6'}.get(SIDE, 'ev') }.npz", **{k: v.astype(np.float32) for k, v in F.items()}); print("saved feat2", list(F)); raise SystemExit
F.update({"uev": np.log1p(uev[users]), "uclk": np.log1p(uclk[users]), "ukeys": np.log1p(ukeys[users]), "hlen": np.log1p(hlen),
          "unc": np.log1p(unc[users]), "udays": udays[users], "urec": np.log1p(np.maximum(ets - lt, 0) / 3600),
          "pop": np.log1p(nclk[items]), "shows": np.log1p(nshow[items]), "ctr": ctr[items],
          "iage": np.log1p(np.maximum(ets - np.where(np.isfinite(first[items]), first[items], ets), 0) / 3600),
          "irec": np.log1p(np.maximum(ets - np.where(np.isfinite(lastc[items]), lastc[items], cut - 7 * 86400), 0) / 3600)})
hk = np.unique(np.repeat(np.arange(len(D["e_ts"])), np.diff(D["h_off"])).astype(np.int64) * NI + D["h_item"].astype(np.int64))
F["rep"] = np.isin(evs.astype(np.int64) * NI + items, hk).astype(float)
np.savez(f"vin/feat_{ {'val': 'va', 'd6': 'd6'}.get(SIDE, 'ev') }.npz", evs=evs, **{k: v.astype(np.float32) for k, v in F.items()})
print(SIDE, "saved", list(F))
