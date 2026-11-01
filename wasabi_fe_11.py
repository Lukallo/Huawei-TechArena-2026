"""Fresh-eyes diag 11 (Fable): leave-ITEM-out vs leave-EVENT-out user context in the 8-sphere item fit.
Production (lsphfit.py): q_e = mean of the user's clicks before c minus this event's own click. A user who clicked
item j before (19% of clicks sit in duplicates) keeps v_j inside q_e, so a repeat click is explained by
self-similarity and teaches v_j little about the user's other clicks. Variant LOI: for every candidate k,
q_e^(-k) excludes all of the user's clicks on k (and this event's click). Same mini fit for both (Adam on unit V,
beta, gamma, c0; user sums refreshed each epoch), init from the C4 SVD head (r7_prep Vn[:, :8]).
Readout: within-event AUC on the pool's VAL_DAY=4 events of cos(Rocchio q_u, v_j) with each fit's V,
non-repeat candidates and all.   VARIANT=loe|loi  (run both)
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

torch.set_num_threads(4)
t0 = time.time()
T0, DAY = 1737331200, 86400
C = T0 + 4 * DAY
EPOCHS = int(os.environ.get("EPOCHS", 6))
T = dict(np.load("data/train.npz")); P = dict(np.load("data/pool/pool_r6_rg.npz"))
NI = 50000; NU = int(np.load("data/meta.npz")["n_users"])
r_ev, r_item, r_click = T["r_ev"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
rs = np.r_[0, np.flatnonzero(np.diff(r_ev) != 0) + 1]
start = np.empty(len(e_ts), np.int64); start[r_ev[rs]] = rs
# click log before C (train clicks + history clicks), dedup on (u, i, minute)
m = (r_click == 1) & (e_ts[r_ev] < C)
hu = np.repeat(e_user, np.diff(h_off)); hm = h_ts < C
u_ = np.r_[e_user[r_ev[m]], hu[hm]].astype(np.int64); i_ = np.r_[r_item[m], h_item[hm]].astype(np.int64)
t_ = np.r_[e_ts[r_ev[m]], h_ts[hm]] // 60
key = np.unique((u_ * NI + i_) * 100000 + (t_ - t_.min())); ui = key // 100000
A = sp.csr_matrix((np.ones(len(ui)), (ui // NI, ui % NI)), shape=(NU, NI)); A.sum_duplicates()
nU = np.asarray(A.sum(1)).ravel()
# training events: pre-C, user has >= 2 logged clicks
pe = np.flatnonzero(e_ts < C); pe = pe[nU[e_user[pe]] >= 2]
rows = start[pe][:, None] + np.arange(10)
cand = r_item[rows].astype(np.int64); yy = r_click[rows].astype(bool)
eu = e_user[pe].astype(np.int64)
ck = cand.argmax(1); has = yy.any(1)
# c_uk: user's logged click count on each candidate; rep_k: candidate in the event's own history
Acoo = A.tocsr()
cuk = np.asarray(Acoo[np.repeat(eu, 10), cand.ravel()]).reshape(-1, 10).astype(np.float32)
hk = np.unique(np.repeat(np.arange(len(e_ts), dtype=np.int64), np.diff(h_off)) * NI + h_item)
q = (np.repeat(pe, 10) * NI + cand.ravel()); j = np.minimum(np.searchsorted(hk, q), len(hk) - 1)
rep = (hk[j] == q).reshape(-1, 10).astype(np.float32)
print(f"train events {len(pe):,} (with click {has.mean():.3f}); candidates with c_uk>0 {np.mean(cuk>0):.4f}  "
      f"[{time.time()-t0:.0f}s]", flush=True)
V0 = np.load("data/r7_real/r7_prep.npz")["Vn"][:, :8].astype(np.float64)
V0 /= np.maximum(np.linalg.norm(V0, axis=1, keepdims=True), 1e-9)
# val readout events
R = P["va_rowidx"]; vev = np.unique(r_ev[R])
vrows = start[vev][:, None] + np.arange(10); vc = r_item[vrows]; vy = r_click[vrows]
vu = e_user[vev]
vq = (np.repeat(vu.astype(np.int64), 10) * NI + vc.ravel())
uk_ = np.unique(np.asarray(A.nonzero()[0], np.int64) * NI + A.nonzero()[1])
jj = np.minimum(np.searchsorted(uk_, vq), len(uk_) - 1); vrep = (uk_[jj] == vq).reshape(-1, 10)


def readout(V):
    Vu = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    Q = np.asarray(A @ Vu); Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
    sc = np.einsum("ed,ekd->ek", Q[vu], Vu[vc])
    out = []
    for mask in (~vrep, np.ones_like(vrep)):
        z = np.where(mask, sc, np.nan); ok = (vy * mask).sum(1) == 1
        zz = z[ok]; yv = (vy * mask)[ok].astype(bool); mm = mask[ok]
        # normalised rank of the clicked row among masked rows
        pos = zz[yv]; cnt = mm.sum(1)
        below = (np.nan_to_num(zz, nan=np.inf) < pos[:, None]).sum(1)
        ties = (zz == pos[:, None]).sum(1) - 1
        r = (below + 0.5 * ties) / np.maximum(cnt - 1, 1)
        out.append(r[cnt > 1].mean())
    return out


print("init readout (non-repeat, all):", [round(x, 5) for x in readout(V0)], flush=True)


def fit(variant):
    V = torch.tensor(V0.copy(), requires_grad=True)
    beta = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    gam = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    c0 = torch.tensor(2.8, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([{"params": [V], "lr": float(os.environ.get("LR", 0.01))}, {"params": [beta, gam, c0], "lr": 0.01}])
    cand_t = torch.tensor(cand); cuk_t = torch.tensor(cuk, dtype=torch.float64); rep_t = torch.tensor(rep, dtype=torch.float64)
    ck_t = torch.tensor(ck); has_t = torch.tensor(has)
    rng = np.random.default_rng(0)
    for ep in range(EPOCHS):
        with torch.no_grad():
            S = torch.tensor(np.asarray(A @ V.detach().numpy()))  # user sums (stale within the epoch)
        nUt = torch.tensor(nU, dtype=torch.float64)
        perm = rng.permutation(len(pe)); tot = 0.0
        for b in range(0, len(pe), 8192):
            ix = perm[b:b + 8192]
            u = torch.tensor(eu[ix]); cd = cand_t[ix]; Vc = V[cd]  # (B,10,8)
            own = torch.where(has_t[ix][:, None], V[cd[torch.arange(len(ix)), ck_t[ix]]].detach(), torch.zeros(len(ix), 8, dtype=torch.float64))
            n_own = has_t[ix].double()
            Su = S[u]; nu = nUt[u]
            if variant == "loe":
                qv = (Su - own) / (nu - n_own).clamp(min=1)[:, None]
                z = torch.einsum("bd,bkd->bk", qv, Vc)
            else:
                # per-candidate context without any of the user's clicks on k (own click removed once)
                c = cuk_t[ix]  # includes this event's click for the clicked item
                isclk = torch.zeros(len(ix), 10, dtype=torch.float64)
                isclk[torch.arange(len(ix))[has_t[ix]], ck_t[ix][has_t[ix]]] = 1.0
                own_not_k = (n_own[:, None] - isclk)  # own click removed separately unless it is k itself
                num = Su[:, None, :] - c[:, :, None] * Vc.detach() - own_not_k[:, :, None] * own[:, None, :]
                den = (nu[:, None] - c - own_not_k).clamp(min=1)
                z = torch.einsum("bkd,bkd->bk", num / den[:, :, None], Vc)
            z = beta * z + gam * rep_t[ix]
            z = torch.cat([z, c0.expand(len(ix))[:, None]], 1)
            tgt = torch.where(has_t[ix], ck_t[ix], torch.full((len(ix),), 10))
            loss = torch.nn.functional.cross_entropy(z, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                V /= V.norm(dim=1, keepdim=True).clamp(min=1e-9)
            tot += loss.item() * len(ix)
        print(f"  {variant} ep {ep}: loss {tot/len(pe):.4f} beta {beta.item():.2f} gamma {gam.item():.2f} c0 {c0.item():.2f} "
              f"readout {[round(x, 5) for x in readout(V.detach().numpy())]} [{time.time()-t0:.0f}s]", flush=True)
    return V.detach().numpy()


for v in (sys.argv[1:] or ["loe", "loi"]):
    fit(v)
