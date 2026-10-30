# Discoverer round 3, part c: are exposure and taste context-specific (time bucket e_tb, day type e_dt)?
# The twin had no context, so "context is flat" was only ever tested on has-click (T8). Within-event, fresh rows,
# VAL_DAY=4 first events. Profiles from the same context vs from all pre-cutoff events, on the same events.
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz'); rev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64)
o2 = np.argsort(rev, kind='stable'); cand = T['r_item'][o2].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o2].reshape(-1, 10).astype(bool)
pe = np.flatnonzero(ets < C); Iu = np.repeat(eu[pe], 10); Ii = cand[pe].ravel(); Iy = yev[pe].ravel(); Iev = np.repeat(pe, 10)
key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel()
_, s, Vt = svds((sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(c, 1) ** .5)).astype(np.float64), k=24, random_state=0)
o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32)
Vf = np.load(f'data/ft_c{C}_k14_r0.4_c0.35_e8.npz')['V']; Vc = Vf - Vf.mean(0); V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T)
vev = np.flatnonzero(ets >= C); vev = vev[np.unique(eu[vev], return_index=True)[1]]
U_ = eu[vev]; Cv = cand[vev]; Yv = yev[vev]
clk = Iy  # logged clicks before the cutoff (their own context known)
hk = np.unique(Iu[clk] * NI + Ii[clk]); fresh = ~np.isin(U_[:, None] * NI + Cv, hk)


def within(S, Mk):
    ok = ((Yv & Mk).sum(1) == 1) & ((Mk & ~Yv).sum(1) > 0)
    s_, y, m = S[ok], Yv[ok], Mk[ok]; sc = s_[y & m][:, None]; neg = m & ~y
    return ((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean(), ok.sum()


def prof(m, X):
    P = np.zeros((NU, X.shape[1])); np.add.at(P, Iu[m], X[Ii[m]]); return P, np.bincount(Iu[m], minlength=NU)


for nm, ctx in (('time bucket e_tb', T['e_tb']), ('day type e_dt', T['e_dt'])):
    cI = ctx[Iev]; cv = ctx[vev]
    Pa, na = prof(~Iy, G); Ca, ca = prof(Iy, V)
    Ps = np.zeros_like(Pa); ns = np.zeros(NU); Cs = np.zeros_like(Ca); cs = np.zeros(NU)
    # same-context profiles, looked up per validation user at the val event's context
    for k in np.unique(ctx):
        P_, n_ = prof((~Iy) & (cI == k), G); C_, c_ = prof(Iy & (cI == k), V)
        sel = cv == k; Ps[U_[sel]] = P_[U_[sel]]; ns[U_[sel]] = n_[U_[sel]]; Cs[U_[sel]] = C_[U_[sel]]; cs[U_[sel]] = c_[U_[sel]]
    okx = (ns[U_] >= 30) & (na[U_] >= 30); okt = (cs[U_] >= 3) & (ca[U_] >= 3)
    ga = np.einsum('bd,bkd->bk', unit(Pa)[U_], G[Cv]); gs = np.einsum('bd,bkd->bk', unit(Ps)[U_], G[Cv])
    ta = np.einsum('bd,bkd->bk', (Ca / np.maximum(ca, 1)[:, None])[U_], V[Cv]); tsm = np.einsum('bd,bkd->bk', (Cs / np.maximum(cs, 1)[:, None])[U_], V[Cv])
    Mx = fresh & okx[:, None]; Mt = fresh & okt[:, None]
    # control: a random subset of all-context events of the same size as the same-context subset
    print(f'{nm}: exposure all-ctx {within(ga, Mx)[0]:.4f} vs same-ctx {within(gs, Mx)[0]:.4f} (events {within(ga, Mx)[1]:,}); '
          f'click-taste all-ctx {within(ta, Mt)[0]:.4f} vs same-ctx {within(tsm, Mt)[0]:.4f} (events {within(ta, Mt)[1]:,}); '
          f'mean share of profile from same ctx: impr {np.mean(ns[U_][okx] / na[U_][okx]):.2f} clicks {np.mean(cs[U_][okt] / ca[U_][okt]):.2f}', flush=True)
    z = lambda x, Mk: (x - x[Mk].mean()) / x[Mk].std()
    for w in (0.25, 0.5):
        print(f'   all + {w} * same-ctx: exposure {within(z(ga, Mx) + w * z(gs, Mx), Mx)[0]:.4f}  taste {within(z(ta, Mt) + w * z(tsm, Mt), Mt)[0]:.4f}')
print(f'done [{time.time()-t0:.0f}s]')
