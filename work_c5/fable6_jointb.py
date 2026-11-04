# FABLE6: joint MAP (U, V, b) WITH item intercepts b_i: z_ik = beta_u u.v_i + b_i, outside c = 3.5, same FISTA steps as the
# tool (JBUA 0.15 per-user beta inside the fit), b step convex (ridge lam). Then the f24 posterior predictive (BUA 0.3) with b
# in posterior + predictive ('jb') and posterior only ('jbp'); stand-in screen vs the reference. Cache: work_c5/fable6_joint_ib<lam>.npz
import os, sys, time, numpy as np, torch
src = open('work_c5/fable6_post.py').read().split('ARMS = os.environ')[0]; exec(src)
LAM = float(os.environ.get('LAM', 1)); OUTER = int(os.environ.get('OUTER', 4)); LSC = float(os.environ.get('LSCALE', 1)); Lu = Lu * LSC; Li = Li * LSC
cache = f'work_c5/fable6_joint_ib{LAM:g}' + (f'_ls{LSC:g}' if LSC != 1 else '') + '.npz'
def probs_b(U, V, b):
    z = Bj[eu][:, None] * torch.einsum('ed,ekd->ek', U[eu], V[Ce]) + b[Ce]; lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)
    return torch.exp(z - lse[:, None])
def step_b(U, V, b, which, iters=150):
    X = (U if which == 'u' else V).clone(); Xp = X.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = X + ((tk - 1) / tn) * (X - Xp); tk = tn
        Uc, Vc = (Yb, V) if which == 'u' else (U, Yb); r = Ye - probs_b(Uc, Vc, b)
        if which == 'u':
            g = Bj[:, None] * (torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + torch.zeros(NU, 8).index_add_(0, wu, Vc[wi])); Xn = Yb + g / Lu[:, None]
        else:
            g = torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * (Bj[eu][:, None] * Uc[eu])[:, None, :]).reshape(-1, 8)) + torch.zeros(NI, 8).index_add_(0, wi, Bj[wu][:, None] * Uc[wu]); Xn = Yb + g / Li[:, None]
        Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True), min=1.0); Xp, X = X, Xn
    return X
def bstep(U, V, b, lam, iters=60):
    L = 0.25 * nimp + lam; bp = b.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = b + ((tk - 1) / tn) * (b - bp); tk = tn
        g = torch.zeros(NI).index_add_(0, Cf, (Ye - probs_b(U, V, Yb)).reshape(-1)) - lam * Yb; bp, b = b, Yb + g / L
    return b
def evll(U, V, b):
    z = Bj[eu][:, None] * torch.einsum('ed,ekd->ek', U[eu], V[Ce]) + b[Ce]
    return ((Ye * z).sum(1) + (Ye.sum(1) == 0).float() * C - torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)).mean().item()
p0 = (Ye.sum(1) == 0).float().mean().item(); print(f'null event ll (no-click share {p0:.3f}, uniform item): {p0 * np.log(p0) + (1 - p0) * (np.log(1 - p0) - np.log(10)):.4f}; joint b14_jbua0.15 in-sample event ll {evll(U0, V0, torch.zeros(NI)):.4f}')
if os.path.exists(cache):
    zc_ = np.load(cache); U, V, b = torch.from_numpy(zc_['U']), torch.from_numpy(zc_['V']), torch.from_numpy(zc_['b'])
else:
    U, V = U0.clone(), V0.clone(); b = bstep(U, V, torch.zeros(NI), LAM); say(f'b0 step: ll {evll(U, V, b):.4f} sd(b) {b.std():.3f} median {b.median():.3f}')
    for it in range(OUTER):
        U = step_b(U, V, b, 'u'); V = step_b(U, V, b, 'v'); b = bstep(U, V, b, LAM)
        say(f'joint+b outer {it}: ll {evll(U, V, b):.4f}, sd(b) {b.std():.3f}, median b {b.median():.3f}, mean |V - V0| {(V / V.norm(dim=1, keepdim=True).clamp(min=1e-9) - V0).norm(dim=1).mean():.3f}, share |U|<0.999 {(U.norm(dim=1) < 0.999).float().mean():.3f}')
    np.savez(cache, U=U.numpy(), V=V.numpy(), b=b.numpy())
IB = b; IBP = True; c, _, _ = column(U, V, Bu, Bu); report(f'jb{LAM:g}', c)
IBP = False; c, _, _ = column(U, V, Bu, Bu); report(f'jbp{LAM:g}', c)
IB = None; c, _, _ = column(U, V, Bu, Bu); report(f'jb{LAM:g}_nob', c)   # new (U, V) but b dropped at inference
say('done')
