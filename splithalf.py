#!/usr/bin/env python3
"""Non-circular split-half reliability of the ITEM factorization (the R3 gate requested independently by
ChatGPT, Perplexity and Fable). Split users into two disjoint halves; estimate item sphere-vectors from each
half with OUR EXACT deployed estimator (SVD of the click matrix -> within-slate softmax fine-tune of item
vectors -> centre / top-8-PC / L2-normalise); orthogonal-Procrustes align one half to the other (the
likelihood is rotation-invariant, so alignment is mandatory); c_AB = mean per-item cosine over items
well-supported in BOTH halves.

Fable's twin prediction: item c_AB ~ 0.64, implying cos-to-truth rho_full ~ 1-(1-c_AB)/4 ~ 0.91.
VERDICT: real-data c_AB ~ twin's  => estimation is at its limit, factorization is EXHAUSTED (answer to R3-Q1
is "no"); real-data c_AB clearly ABOVE twin's => the twin under-states reliability, recoverable headroom
exists, build the marginal-MLE MCEM. On the twin we ALSO know the truth, so we print true cos-to-truth and
check that split-half c_AB tracks it (validates the measure, non-circular: twin truth is fresh vectors).

  python splithalf.py                           # real data
  DATA_DIR=data_twin_b67 python splithalf.py    # twin: also reports true cos-to-truth
"""
import os, sys, time
import numpy as np, torch
import scipy.sparse as sp
from scipy.sparse.linalg import svds
torch.set_num_threads(int(os.environ.get("NTHREAD", 14)))
F32 = np.float32
DATA = os.environ.get("DATA_DIR", "data")
DAY, T0 = 86400, 1737331200
c = T0 + int(os.environ.get("VAL_DAY", 6)) * DAY
K_SVD = int(os.environ.get("K_SVD", 14)); D = 8
SVD_ROW, SVD_COL = 0.4, 0.35
FT_EPOCHS = int(os.environ.get("FT_EPOCHS", 6)); SCALE = 3.0; HL = 20
t_start = time.time()
def log(m): print(f"[{time.time()-t_start:6.1f}s] {m}", flush=True)

meta = dict(np.load(f"{DATA}/meta.npz")) if os.path.exists(f"{DATA}/meta.npz") else {}
NU = int(meta.get("n_users", 54456)); NI = int(meta.get("n_items", 50000))
T = dict(np.load(f"{DATA}/train.npz"))
log(f"loaded {DATA}/train.npz  users {NU:,} items {NI:,}  cutoff day {(c-T0)//DAY}")

# ---- per-event slate structure -------------------------------------------------
o = np.argsort(T["r_ev"], kind="stable")
C = T["r_item"][o].reshape(-1, 10).astype(np.int64)
Y = T["r_click"][o].reshape(-1, 10).astype(np.int8)
u_ev = T["e_user"].astype(np.int64); ts_ev = T["e_ts"]
E = len(u_ev)
# padded per-event history (last <=HL clicked items before the event)
hoff = T["h_off"]; hitem = T["h_item"].astype(np.int64)
cnt = np.diff(hoff)
Hpad = np.full((E, HL), -1, np.int64)
has = np.where(cnt > 0)[0]
for j in range(HL):                     # fill from the newest backwards
    src = hoff[has + 1] - 1 - j
    ok = src >= hoff[has]
    Hpad[has[ok], HL - 1 - j] = hitem[src[ok]]
log("built slate + padded-history structures")

# ---- user split ----------------------------------------------------------------
rng = np.random.default_rng(0)
perm = rng.permutation(NU)
half_of_user = np.ones(NU, np.int8); half_of_user[perm[:NU // 2]] = 0

# history-click rows (user,item,ts) expanded from CSR, for the click matrix
hu = np.repeat(np.arange(E), cnt).astype(np.int64)        # event index -> user
hu = u_ev[hu]
hts = T["h_ts"]

def estimate_half(h):
    """Return (V8 [NI x 8] sphere, support[NI]) for the users in half h, using data strictly before c."""
    uinh = half_of_user == h
    # clicks that build the item vectors: train clicks (ts<c) + history clicks (ts<c) for this half's users
    ce = (ts_ev < c) & uinh[u_ev] & (Y.max(1) == 1)       # clicked training events in half
    cu_tr = u_ev[ce]; ci_tr = C[ce][Y[ce] == 1]
    hm = (hts < c) & uinh[hu]
    cu = np.concatenate([cu_tr, hu[hm]]); ci = np.concatenate([ci_tr, hitem[hm]])
    support = np.bincount(ci, minlength=NI).astype(np.int64)
    # --- SVD of the (row/col-normalised) user x item click matrix
    key = cu * NI + ci
    uk, kc = np.unique(key, return_counts=True)
    X = sp.csr_matrix((1.0 + np.log(kc), (uk // NI, uk % NI)), shape=(NU, NI))
    rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), SVD_ROW)) @ X
    cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), SVD_COL))
    _, _, Vt = svds(X.astype(np.float64), k=K_SVD, random_state=0)
    V0 = (Vt.T / (np.linalg.norm(Vt.T, axis=1, keepdims=True) + 1e-9)).astype(F32)
    log(f"  half {h}: {ce.sum():,} clicked events, {len(cu):,} click rows, SVD done")
    # --- within-slate softmax fine-tune of item vectors (query = current-vector history mean)
    fe = np.where(ce)[0]                                   # fine-tune on this half's clicked events
    Cb = torch.from_numpy(C[fe]); Hb = torch.from_numpy(Hpad[fe]); pos = torch.from_numpy((Y[fe].argmax(1)).astype(np.int64))
    V = torch.nn.Parameter(torch.from_numpy(V0.copy()))
    opt = torch.optim.Adam([V], lr=3e-3)
    n = len(fe); bs = 20000
    for ep in range(FT_EPOCHS):
        pm = torch.randperm(n); tot = 0.0
        for s in range(0, n, bs):
            idx = pm[s:s + bs]
            hh = Hb[idx]; hm2 = (hh >= 0).float()
            q = (V[hh.clamp(min=0)] * hm2[..., None]).sum(1) / hm2.sum(1).clamp(min=1)[:, None]
            q = torch.nn.functional.normalize(q, dim=1)
            z = SCALE * torch.einsum("bd,bkd->bk", q, V[Cb[idx]])
            loss = torch.nn.functional.cross_entropy(z, pos[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
    Vf = V.detach().numpy()
    # --- centre, keep top-8 PCs, L2-normalise to the sphere (the deployed projection)
    Vc = Vf - Vf.mean(0)
    W = np.linalg.svd(Vc, full_matrices=False)[2][:D]
    V8 = Vc @ W.T; V8 = (V8 / (np.linalg.norm(V8, axis=1, keepdims=True) + 1e-9)).astype(F32)
    log(f"  half {h}: fine-tune + projection done (nll {tot/n:.4f})")
    return V8, support

def procrustes(A, B):
    """Orthogonal R minimising ||A - B R||_F;  returns B@R."""
    M = B.T @ A
    Uu, _, Wt = np.linalg.svd(M)
    return (Uu @ Wt)

VA, sA = estimate_half(0)
VB, sB = estimate_half(1)

print("\n=== split-half item-vector reliability ===", flush=True)
print(f"{'min support (both halves)':28s} {'#items':>8s} {'c_AB':>8s} {'rho_full*':>10s}", flush=True)
for S in (1, 5, 10, 20, 50):
    shared = np.where((sA >= S) & (sB >= S))[0]
    if len(shared) < 50:
        print(f"{S:28d} {len(shared):>8d}   (too few)", flush=True); continue
    R = procrustes(VA[shared], VB[shared])
    cos = np.einsum("id,id->i", VA[shared], VB[shared] @ R)
    cAB = float(cos.mean()); rho = 1 - (1 - cAB) / 4
    print(f"{S:28d} {len(shared):>8d} {cAB:>8.4f} {rho:>10.4f}", flush=True)
print("(*rho_full = model-based cos-to-truth estimate 1-(1-c_AB)/4; Fable's twin prediction: c_AB~0.64, rho~0.91)", flush=True)

# ---- twin oracle: we know the truth, so report it directly (non-circular) ------
if os.path.exists(f"{DATA}/truth.npz"):
    tr = np.load(f"{DATA}/truth.npz"); Vtrue = tr["V"].astype(F32)
    Vtn = Vtrue / (np.linalg.norm(Vtrue, axis=1, keepdims=True) + 1e-9)
    print("\n=== twin oracle: true cos-to-truth of each half (Procrustes to truth) ===", flush=True)
    for S in (1, 5, 10, 20):
        shared = np.where((sA >= S) & (sB >= S))[0]
        if len(shared) < 50: continue
        rA = procrustes(Vtn[shared], VA[shared]); rB = procrustes(Vtn[shared], VB[shared])
        cA = np.einsum("id,id->i", Vtn[shared], VA[shared] @ rA).mean()
        cB = np.einsum("id,id->i", Vtn[shared], VB[shared] @ rB).mean()
        print(f"  min support {S:3d}: cos(V_A,truth) {cA:.4f}  cos(V_B,truth) {cB:.4f}", flush=True)
    print("(if split-half c_AB tracks true cos-to-truth here, the real-data c_AB is a trustworthy proxy)", flush=True)
else:
    print("\n(no truth.npz: real data. Compare c_AB above to the twin's c_AB from `DATA_DIR=data_twin_b67`.)", flush=True)
log("done")
