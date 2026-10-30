# Discoverer round 6 follow-up: the Q15 rule (2-fold global item basis) on the twin and on real, same light estimator.
# Users of half h are scored with a basis that excludes half-h users' post-C4 rows but keeps the other half's later rows
# (label-free impressions). User side unchanged: own pre-C4 impressions + own slate.
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_cmp.py'), encoding='utf8').read()
exec(compile(src[:src.index('# ================================================================== step 3')], 'r6_cmp_prefix', 'exec'))
pe = np.flatnonzero(ets < C4)
def q15_feats(Cw, Fbase):
    Cvw = Cw[vev]; out = {k: Fbase[k].copy() for k in ('lpi', 'grp', 'win')}
    Iu_ = np.r_[np.repeat(eu[pe], 10), np.repeat(U, 10)]; Ii_ = np.r_[Cw[pe].ravel(), Cvw.ravel()]
    hu_ = np.zeros(NU, bool); hu_[U[half]] = True
    for hh in (True, False):
        post_other = (ets >= C4) & (hu_[eu] != hh)
        Gq, lq, nq = basis(np.r_[Iu_, np.repeat(eu[post_other], 10)], np.r_[Ii_, Cw[post_other].ravel()])
        mq = group_means(Gq, lq, nq.astype(float)); lq0 = np.maximum(lq, 0)
        Eq = unit(user_sum(Iu_, Ii_, Gq)).astype(F32)
        nugq = np.bincount(Iu_ * K + lq0[Ii_], minlength=NU * K).reshape(NU, K).astype(float); pgq = nugq.sum(0) / nugq.sum()
        pihq = (nugq + 5 * pgq) / (nugq.sum(1, keepdims=True) + 5)
        sel = half if hh else ~half; Us = U[sel]; Cs = Cvw[sel]
        out['lpi'][sel] = np.log(pihq[Us[:, None], lq0[Cs]] / pgq[lq0[Cs]])
        out['grp'][sel] = np.einsum('bd,bkd->bk', Eq[Us], mq[lq0[Cs]])
        out['win'][sel] = np.einsum('bd,bkd->bk', Eq[Us], Gq[Cs] - mq[lq0[Cs]])
    return out
for wn in ('twin', 'real'):
    F, Z, aux, A = FT[wn]; W = worlds[wn]; Fq = dict(F, **q15_feats(W['C'], F))
    if wn == 'twin':
        Pt = W['p'][vev].astype(np.float64); draws = [W['Y'][vev]] + [draw_labels(Pt) for _ in range(5)]
    else:
        draws = [W['Y'][vev]]
    for nm, FF in (('estimator', F), ('Q15 2-fold basis', Fq)):
        X = stack(FF, CAND); r = []
        for Yd in draws:
            P = crossfit(X, Z, Yd); r.append((AUC(Yd.ravel(), P.ravel()), np.nanmean(ev_within(P, Yd)), AUC(Yd.any(1), P.sum(1))))
        m = np.mean(r, 0); log(f'{wn} {nm:20s} global {m[0]:.5f} within {m[1]:.5f} has {m[2]:.5f}')
guard('end')
