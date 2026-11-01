# Discoverer round 6 follow-up: user-side exposure estimation. The real Dirichlet-multinomial concentration is
# alpha0 ~ 32 (r6_twin3.out), but lpi_hat (and Q20/Q23 specs) shrink with 5 pseudo-counts. Compare, on twin and real:
# posterior-mean log ratio with alpha = 5 / 32 / 64, and the posterior E[log pi] (digamma) at alpha 32.
import os
from scipy.special import digamma
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_cmp.py'), encoding='utf8').read()
exec(compile(src[:src.index('# ================================================================== step 3')], 'r6_cmp_prefix', 'exec'))
pe = np.flatnonzero(ets < C4)
for wn in ('twin', 'real'):
    F, Z, aux, A = FT[wn]; W = worlds[wn]; C = W['C']; Cv = C[vev]
    Iu = np.r_[np.repeat(eu[pe], 10), np.repeat(U, 10)]; Ii = np.r_[C[pe].ravel(), Cv.ravel()]
    G4, lab4, ni4 = basis(Iu, Ii); l4 = np.maximum(lab4, 0)
    nug = np.bincount(Iu * K + l4[Ii], minlength=NU * K).reshape(NU, K).astype(float); pg = nug.sum(0) / nug.sum()
    arms = {}
    for al in (5, 32, 64):
        pih = (nug + al * pg) / (nug.sum(1, keepdims=True) + al); arms[f'mean, alpha {al}'] = np.log(pih[U[:, None], l4[Cv]] / pg[l4[Cv]])
    a_ = nug + 32 * pg; arms['E[log pi], alpha 32'] = (digamma(a_) - digamma(a_.sum(1, keepdims=True)))[U[:, None], l4[Cv]] - np.log(pg[l4[Cv]])
    if wn == 'twin':
        Pt = W['p'][vev].astype(np.float64); draws = [W['Y'][vev]] + [draw_labels(Pt) for _ in range(5)]
    else:
        draws = [W['Y'][vev]]
    for nm, lp in arms.items():
        X = stack(dict(F, lpi=lp), CAND); r = []
        for Yd in draws:
            P = crossfit(X, Z, Yd); r.append((AUC(Yd.ravel(), P.ravel()), np.nanmean(ev_within(P, Yd)), AUC(Yd.any(1), P.sum(1))))
        m = np.mean(r, 0); log(f'{wn} lpi {nm:22s} global {m[0]:.5f} within {m[1]:.5f} has {m[2]:.5f}')
guard('end')
