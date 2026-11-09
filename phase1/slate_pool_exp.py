"""Issue #3, check 2 (+ check 3): is the pool of items shown to a user centred on the user's taste?
(a) does the held-out clicked item sit closer to the user's own pool centroid than to a random user's?
(b) the pool as a taste observation with a free weight (either sign) on top of the PSKIP posterior.
Pools: train rows before c, optionally + the validation event's own slate and + the eval slates (label-free).

  VAL_DAY=4 K_SVD=14 python slate_pool_exp.py
"""
import numpy as np

import slate_common as S

F32, D, NU, Vu = S.F32, S.D, S.NU, S.Vu
P = S.P
rng = np.random.default_rng(0)


def pool(parts):
    u, i, _ = S.shown(*parts)
    Ps = np.zeros((NU, D), F32); np.add.at(Ps, u, Vu[i])
    return Ps, np.bincount(u, minlength=NU)


def unit(A):
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)


def boot_mean(d, B=1000):
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return f"{d.mean():+.4f} [{np.percentile(m, 2.5):+.4f}, {np.percentile(m, 97.5):+.4f}]"


Ps, n = pool(["train"])
pc = unit(Ps)
yc = S.y == 1
uc, vc = S.ru[yc], Vu[S.it[yc]]
ok = n[uc] > 0
uc, vc = uc[ok], vc[ok]
pool_users = np.where(n > 0)[0]
rnd_u = rng.choice(pool_users, len(uc))
own, rnd = np.einsum("ij,ij->i", pc[uc], vc), np.einsum("ij,ij->i", pc[rnd_u], vc)
print(f"(a) {len(uc):,} held-out clicks of users with a past pool (pool = train slates before c)")
print(f"    cos(clicked item, own pool centroid) {own.mean():.4f} vs random user's {rnd.mean():.4f}: "
      f"diff {boot_mean(own - rnd)}, own > random in {(own > rnd).mean():.3f}")
# the same for the skipped candidates of those events: closeness to the pool is it a click signal or just 'was shown'?
ys = (S.y == 0) & (n[S.ru] > 0) & np.repeat(S.has, 10)
cs = np.einsum("ij,ij->i", pc[S.ru[ys]], Vu[S.it[ys]])
print(f"    cos(skipped candidate in the same clicked events, own pool centroid) {cs.mean():.4f}")
tq = unit(S.Qs_sum)
own_t, rnd_t = np.einsum("ij,ij->i", tq[uc], vc), np.einsum("ij,ij->i", tq[rnd_u], vc)
print(f"    for scale, click-taste centroid: own {own_t.mean():.4f} vs random user's {rnd_t.mean():.4f}")
hasc = (n > 0) & (np.linalg.norm(S.Qs_sum, axis=1) > 0)
uu = np.where(hasc)[0]
print(f"    cos(pool centroid, click-taste centroid): same user {np.einsum('ij,ij->i', pc[uu], tq[uu]).mean():.4f} "
      f"vs random pair {np.einsum('ij,ij->i', pc[uu], tq[rng.permutation(uu)]).mean():.4f}")
# control: the pool above contains the user's own clicked items. Without them, is what the generator shows still near taste?
mtr = S.T["r_ts"] < S.c
mk = mtr & (S.T["r_click"] == 0)
Pk = np.zeros((NU, D), F32); np.add.at(Pk, S.T["r_user"][mk], Vu[S.T["r_item"][mk]])
pk_ = unit(Pk); ok2 = np.bincount(S.T["r_user"][mk], minlength=NU)[uc] > 0
d_k = np.einsum("ij,ij->i", pk_[uc], vc) - np.einsum("ij,ij->i", pk_[rnd_u], vc)
print(f"    pool WITHOUT the user's clicked items: cos to held-out click own - random {boot_mean(d_k[ok2])}")
print(f"    ... and to the click-taste centroid: same user {np.einsum('ij,ij->i', pk_[uu], tq[uu]).mean():+.4f} "
      f"vs random pair {np.einsum('ij,ij->i', pk_[uu], tq[rng.permutation(uu)]).mean():+.4f}")
# the validation event's own slate (fully label-free, the analogue of an eval slate) vs the user's click taste before c
sm = unit(Vu[S.it].reshape(-1, 10, D).sum(1)); okq = np.linalg.norm(S.Qs_sum[S.ue], axis=1) > 0
d_o = np.einsum("ij,ij->i", sm[okq], tq[S.ue[okq]]) - np.einsum("ij,ij->i", sm[okq], tq[rng.permutation(S.ue[okq])])
print(f"    own slate centroid vs click taste, own user - random user: {boot_mean(d_o)}  ({okq.sum():,} events)")

p0 = S.pclick(S.Z0)
print(f"\n(b) baseline PSKIP posterior (postF): within {S.within_ev(S.Z0).mean():.4f}  global {S.roc_auc_score(S.y, p0):.4f}")
for parts in (["train"], ["train", "own"], ["train", "eval"], ["train", "own", "eval"]):
    Ps, n = pool(parts)
    pc = unit(Ps)
    tag = "+".join(parts)
    f = np.einsum("ij,ij->i", pc[S.ru], Vu[S.it])
    print(f"--- pool = {tag}  (users with a pool among val events: {(n[S.ue] > 0).mean():.3f})")
    print(f"  pool-centroid cosine alone: within {S.within_ev(f).mean():.4f}")
    for w in (-0.1, -0.03, -0.01, 0.01, 0.03, 0.1):      # per shown item, like the skip weight
        Z = S.struct_logit(S.MK + w * S.bt * Ps)
        print(S.fmt(f"  taste obs: M + {w:+.2f} * beta * sum(pool)", S.compare(p0, S.pclick(Z), S.Z0, Z)), flush=True)
    for a in (-1.0, -0.3, 0.3, 1.0):                     # centroid with a fixed total mass
        Z = S.struct_logit(S.MK + a * S.bt * pc)
        print(S.fmt(f"  taste obs: M + {a:+.1f} * beta * unit centroid", S.compare(p0, S.pclick(Z), S.Z0, Z)), flush=True)
    for w in (-0.5, -0.2, 0.2, 0.5):
        Z = S.Z0 + w * f
        print(S.fmt(f"  feature: postF + {w:+.1f} * cos(pool, cand)", S.compare(p0, S.pclick(Z), S.Z0, Z)), flush=True)
