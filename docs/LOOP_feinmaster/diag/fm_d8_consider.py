"""fm-discoverer round 8, F33: CONSIDERATION-SET MNL (each slate item examined independently with prob q, then MNL with outside
option over the examined items) vs the plain outside-option MNL, with the joint b14 MAP U, V fixed.
P(click i) = q * E_{S ~ Bern(q) on the other 9} [ e^{z_i} / (e^c + e^{z_i} + sum_{j in S} e^{z_j}) ], z = beta u.v (MC, M masks).
Step 1 (likelihood; grid1 = beta 10/14/20 x q 1..0.45 in fm_d8_consider_grid1.out, best at the beta 10 edge, so this grid): (q, c, beta) fitted by grid on events in days 0-2, NLL read on day-3 events (< C4); MNL = q 1.
Step 2 (only if the held-out NLL improves): val predictive under the consideration model at the MAP u, gated over P5 as
log p and as (log p_consider - log p_MNL), with early/late halves.
Leak-free: U, V fitted on events < C4 + warm-up clicks < T0; parameters fitted on events < C4; val labels only in AUCs / g.
"""
import torch
from fm_d8_common import *
torch.set_num_threads(5)
torch.manual_seed(0)
U = np.load(f"{FMR}/data/fm_b2_joint_b14_U.npy"); V = np.load(f"{FMR}/data/fm_b2_joint_b14_V.npy")
Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
day = (T["e_ts"] - T0) // DAY
Uq, Vq = torch.from_numpy(Un.astype(np.float32)), torch.from_numpy(V.astype(np.float32))
M = 48
MASK = (torch.rand(M, 10, 10) < 1.0)  # placeholder, replaced per q


def cos_ev(idx):
    return torch.einsum("ed,eid->ei", Uq[torch.from_numpy(T["e_user"][idx].astype(np.int64))],
                        Vq[torch.from_numpy(cand[idx].astype(np.int64))])


def probs(cs, q, c, beta, gen):
    """cs (E,10) cosines -> (E,10) click probabilities under the consideration model (q 1 = plain MNL)."""
    ez = torch.exp(beta * cs - beta)                               # scaled by e^{-beta} for stability
    ecs = np.exp(c - beta)
    if q >= 1.0:
        return ez / (ecs + ez.sum(1, keepdim=True))
    out = torch.zeros_like(ez)
    for _ in range(2):
        B_ = (torch.rand((M,) + ez.shape, generator=gen) < q).float()   # (M,E,10) examined flags
        tot = (B_ * ez[None]).sum(2, keepdim=True)                        # (M,E,1)
        # click i requires i examined: p_i = q * E[ e_i / (ecs + e_i + others examined) ]
        others = tot - B_ * ez[None]
        out += (q * ez[None] / (ecs + ez[None] + others)).mean(0)
    return out / 2


def nll(cs, Y, q, c, beta, seed=0):
    g = torch.Generator().manual_seed(seed); tot = 0.0
    for a in range(0, len(cs), 20000):
        p = probs(cs[a:a + 20000], q, c, beta, g).clamp(1e-9, 1)
        p0 = (1 - p.sum(1)).clamp(1e-9, 1)
        yy = Y[a:a + 20000]
        tot += float(-(yy * torch.log(p)).sum() - ((1 - yy.sum(1)) * torch.log(p0)).sum())
    return tot / len(cs)


rng = np.random.default_rng(0)
tr = np.flatnonzero(day <= 2); te = np.flatnonzero(day == 3)
tr = rng.choice(tr, 60000, replace=False); te = rng.choice(te, 60000, replace=False)
cs_tr, cs_te = cos_ev(tr), cos_ev(te)
Y_tr, Y_te = torch.from_numpy(yev[tr].astype(np.float32)), torch.from_numpy(yev[te].astype(np.float32))
res = []
for beta in (6.0, 8.0, 10.0, 12.0):
    for q in (1.0, 0.95, 0.9, 0.85, 0.8):
        cbest = min(np.arange(1.0, 8.01, 0.25), key=lambda c: nll(cs_tr, Y_tr, q, c, beta))
        cbest = min(np.arange(cbest - 0.2, cbest + 0.201, 0.05), key=lambda c: nll(cs_tr, Y_tr, q, c, beta))
        a_, b_ = nll(cs_tr, Y_tr, q, cbest, beta), nll(cs_te, Y_te, q, cbest, beta)
        res.append((beta, q, cbest, a_, b_))
        print(f"  beta {beta:4.0f} q {q:.2f} c {cbest:.2f}: train NLL {a_:.5f} held-out day-3 NLL {b_:.5f}", flush=True)
best = min(res, key=lambda r: r[3])
mnl = min([r for r in res if r[1] == 1.0], key=lambda r: r[3])
print(f"best by train NLL {best}; best MNL {mnl}; held-out gain {mnl[4] - best[4]:+.5f} per event", flush=True)

if best[1] < 1.0:
    vcs = torch.einsum("ed,eid->ei", Uq[torch.from_numpy(vuser)], Vq[torch.from_numpy(T["r_item"][ri].reshape(-1, 10).astype(np.int64))])
    g = torch.Generator().manual_seed(1)
    pc = torch.cat([probs(vcs[a:a + 20000], best[1], best[2], best[0], g) for a in range(0, E, 20000)]).numpy().ravel()
    pm = torch.cat([probs(vcs[a:a + 20000], 1.0, mnl[2], mnl[0], g) for a in range(0, E, 20000)]).numpy().ravel()
    lc, lm = np.log(pc + 1e-12), np.log(pm + 1e-12)
    np.save(f"{FMR}/data/fm_d8_consider_va.npy", lc.astype(np.float32))
    print(f"AUC consider {AUC(y, lc):.5f} MNL {AUC(y, lm):.5f}; corr {np.corrcoef(lc, lm)[0, 1]:.4f}", flush=True)
    noise(1)
    gate(std(lm), "F33 control: plug-in MNL log p")
    gate(std(lc), "F33 consideration-set log p")
    gate(std(lc - lm), "F33 log p_consider - log p_MNL")
    pa_c = np.repeat(np.log(pc.reshape(-1, 10).sum(1)), 10); pa_m = np.repeat(np.log(pm.reshape(-1, 10).sum(1)), 10)
    gate(std(pa_c - pa_m), "F33 event log P(any) consider - MNL (between)")
