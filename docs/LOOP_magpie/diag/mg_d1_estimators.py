"""magpie discoverer diag 1: how decorrelated can a *raw* alternative factor estimator be at the VAL_DAY=4 cutoff?

Fits, from pre-cutoff data only (cutoff 1737676800 = 24 Jan 00:00), two cheap estimators that differ from the team
recipe (SVD -> MNL fine-tune -> 8-sphere -> vMF posterior) and from rglgb (WALS squared loss with skip confidences):
  B  logistic MF: per-row Bernoulli on observed clicks (train + pre-cutoff history log) and observed skips only,
     no implicit zeros, rank 32, item/user biases.
  C  within-slate MNL MF: softmax over the 10 slate items of pre-cutoff clicked events (no no-click option),
     plus a sampled softmax (9 random negatives) for the history-log clicks. Rank 32.
  C0 = C initialised from B (staged).
Scores every pool row (C:/Users/luka/magpie_pool/pool_r6_rg.npz) by p_u.q_i (+ b_i) and prints standalone AUC,
within-event AUC and within-event Spearman vs the r6_rg blend and vs rglgb. Reference rows: the team's own raw
columns (sph_full, ft_full, post10, svd_uv, postJ_pclick) from data/s4sf_k24_Xva.npy.
Leak: items/users fitted from events with e_ts < cutoff and history entries with h_ts < cutoff only. The user's own
post-cutoff history is NOT folded in here (so B/C standalone is a lower bound). RAM < 1.5 GB, about 10 min CPU.
"""
import os, sys, time
import numpy as np, torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
D = "data"; CUT = 1737676800; K = int(os.environ.get("K", 32)); EP = int(os.environ.get("EP", 12))
OUT = os.environ.get("OUT", "C:/Users/luka/AppData/Local/Temp/claude/mg_d1")
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
z = np.load(f"{D}/train.npz"); P = np.load("C:/Users/luka/magpie_pool/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = int(e_user.max()) + 1, 50000
y = P["y_va"].astype(np.int8); ri = P["va_rowidx"]
rk = lambda v: rankdata(v) / len(v)
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
blend = rk(sum(W0[n] * rk(P[f"va_{n}"]) for n in W0)); rg = P["va_rglgb"]
vu, vi, vev = r_user[ri], r_item[ri], r_ev[ri]
assert (vev.reshape(-1, 10) == vev.reshape(-1, 10)[:, :1]).all()


def within_spearman(a, b):
    A = rankdata(a.reshape(-1, 10), axis=1); B = rankdata(b.reshape(-1, 10), axis=1)
    A -= A.mean(1, keepdims=True); B -= B.mean(1, keepdims=True)
    den = np.sqrt((A * A).sum(1) * (B * B).sum(1)); ok = den > 0
    return float(((A * B).sum(1)[ok] / den[ok]).mean())


def within_auc(s):
    S = s.reshape(-1, 10); Y = y.reshape(-1, 10); has = Y.sum(1) == 1
    S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


def report(name, s):
    print(f"{name:28s} AUC {roc_auc_score(y, s):.5f} within-AUC {within_auc(s):.4f} | within Spearman vs blend "
          f"{within_spearman(s, blend):.4f} vs rglgb {within_spearman(s, rg):.4f}", flush=True)


# ---- references: team raw columns
cols = open(f"{D}/s4sf_k24_cols.txt").read().split(); Rva = np.load(f"{D}/s4sf_k24_Rva.npy")
pos = {r: i for i, r in enumerate(Rva.tolist())}; idx = np.array([pos[r] for r in ri.tolist()])
X = np.load(f"{D}/s4sf_k24_Xva.npy", mmap_mode="r")
report("blend (in-sample)", blend); report("rglgb", rg)
for c in ["svd_uv", "ft_full", "sph_full", "post10", "postJ_pclick", "i_ctr"]:
    report(f"team col {c}", np.asarray(X[idx, cols.index(c)], dtype=np.float64))
del X

# ---- pre-cutoff data
pre_ev = e_ts < CUT; pre_row = pre_ev[r_ev]
cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
# history log, pre-cutoff entries from every event's history (all users, including val users' pre-cutoff clicks)
ev_of_h = np.repeat(np.arange(len(e_user)), np.diff(h_off)); hu = e_user[ev_of_h]
hk = h_ts < CUT
log_pairs = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
pu, pi = log_pairs // NI, log_pairs % NI
skip_pairs = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); su, si = skip_pairs // NI, skip_pairs % NI
print(f"pre-cutoff events {pre_ev.sum()}, click-log pairs {len(pu)} (users {len(np.unique(pu))}, items {len(np.unique(pi))}), "
      f"skip pairs {len(su)}; {time.time()-t0:.0f}s", flush=True)


class MF(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.P = torch.nn.Embedding(NU, K); s.Q = torch.nn.Embedding(NI, K); s.bi = torch.nn.Embedding(NI, 1); s.bu = torch.nn.Embedding(NU, 1)
        torch.nn.init.zeros_(s.P.weight); torch.nn.init.normal_(s.Q.weight, std=0.1); torch.nn.init.zeros_(s.bi.weight); torch.nn.init.zeros_(s.bu.weight)
        s.g = torch.nn.Parameter(torch.zeros(1))
    def score(s, u, i, bu=True):
        out = (s.P(u) * s.Q(i)).sum(-1) + s.bi(i).squeeze(-1) + s.g
        return out + s.bu(u).squeeze(-1) if bu else out


def val_scores(m, bu):
    m.eval()
    with torch.no_grad():
        return m.score(torch.from_numpy(vu.astype(np.int64)), torch.from_numpy(vi.astype(np.int64)), bu).numpy().astype(np.float64)


# ---- B: logistic MF on observed rows
LAM = float(os.environ.get("LAM_B", 0.03)); BS = 1 << 18
U = torch.from_numpy(np.concatenate([pu, su]).astype(np.int64)); I = torch.from_numpy(np.concatenate([pi, si]).astype(np.int64))
Y = torch.from_numpy(np.concatenate([np.ones(len(pu)), np.zeros(len(su))]).astype(np.float32))
mB = MF(); opt = torch.optim.Adam(mB.parameters(), lr=float(os.environ.get("LR_B", 0.01)))
for ep in range(EP):
    perm = torch.randperm(len(U)); tot = 0.0
    for b in range(0, len(U), BS):
        j = perm[b:b + BS]; u, i, yy = U[j], I[j], Y[j]
        s = mB.score(u, i); loss = torch.nn.functional.binary_cross_entropy_with_logits(s, yy)
        reg = LAM * ((mB.P(u) ** 2).sum(-1).mean() + (mB.Q(i) ** 2).sum(-1).mean() + (mB.bi(i) ** 2).mean())
        opt.zero_grad(); (loss + reg).backward(); opt.step(); tot += loss.item() * len(j)
    if ep % 3 == 2 or ep == EP - 1:
        print(f"  B ep {ep} loss {tot/len(U):.4f} {time.time()-t0:.0f}s", end=" | "); report("B logMF", val_scores(mB, True))
sB = val_scores(mB, True); report("B logMF (no b_u)", val_scores(mB, False)); np.save(f"{OUT}/mg_d1_B_va.npy", sB)

# ---- C: within-slate MNL on pre-cutoff clicked events + sampled softmax on the click log
ev_pre = np.where(pre_ev)[0]
rows = np.where(pre_row)[0].reshape(-1, 10); ev_rows = r_ev[rows[:, 0]]; assert (r_ev[rows] == ev_rows[:, None]).all()
clk = r_click[rows]; has = clk.sum(1) == 1
SU = torch.from_numpy(e_user[ev_rows[has]].astype(np.int64)); SI = torch.from_numpy(r_item[rows[has]].astype(np.int64)); ST = torch.from_numpy(clk[has].argmax(1))
LU = torch.from_numpy(pu.astype(np.int64)); LI = torch.from_numpy(pi.astype(np.int64))
print(f"clicked slates {len(SU)}, log pairs {len(LU)}", flush=True)


def fit_C(m, tag, lr=0.01, lam=float(os.environ.get("LAM_C", 0.03)), ep_n=EP, wlog=1.0):
    opt = torch.optim.Adam(m.parameters(), lr=lr); BSs = 1 << 14
    for ep in range(ep_n):
        perm = torch.randperm(len(SU)); perm2 = torch.randperm(len(LU)); tot = 0.0
        nb = (len(SU) + BSs - 1) // BSs; bl = (len(LU) + nb - 1) // nb
        for b in range(nb):
            j = perm[b * BSs:(b + 1) * BSs]; u, it, t = SU[j], SI[j], ST[j]
            lg = (m.P(u).unsqueeze(1) * m.Q(it)).sum(-1) + m.bi(it).squeeze(-1)
            loss = torch.nn.functional.cross_entropy(lg, t)
            j2 = perm2[b * bl:(b + 1) * bl]; u2, i2 = LU[j2], LI[j2]
            neg = torch.randint(0, NI, (len(j2), 9)); it2 = torch.cat([i2.unsqueeze(1), neg], 1)
            lg2 = (m.P(u2).unsqueeze(1) * m.Q(it2)).sum(-1) + m.bi(it2).squeeze(-1)
            loss2 = torch.nn.functional.cross_entropy(lg2, torch.zeros(len(j2), dtype=torch.long))
            reg = lam * ((m.P(u) ** 2).sum(-1).mean() + (m.Q(it) ** 2).sum(-1).mean() + (m.P(u2) ** 2).sum(-1).mean())
            opt.zero_grad(); (loss + wlog * loss2 + reg).backward(); opt.step(); tot += loss.item() * len(j)
        if ep % 3 == 2 or ep == ep_n - 1:
            print(f"  {tag} ep {ep} slate-loss {tot/len(SU):.4f} {time.time()-t0:.0f}s", end=" | "); report(tag, val_scores(m, False))
    return val_scores(m, False)


mC = MF(); sC = fit_C(mC, "C slateMNL"); np.save(f"{OUT}/mg_d1_C_va.npy", sC)
mC0 = MF(); mC0.load_state_dict(mB.state_dict()); sC0 = fit_C(mC0, "C0 slateMNL from B", lr=0.003, ep_n=max(3, EP // 2))
np.save(f"{OUT}/mg_d1_C0_va.npy", sC0)
# cross-correlations among the new estimators and the team's raw sphere column
report("rank-avg B+C", rk(sB) + rk(sC))
print(f"within Spearman B vs C {within_spearman(sB, sC):.4f}, B vs C0 {within_spearman(sB, sC0):.4f}; done {time.time()-t0:.0f}s")
