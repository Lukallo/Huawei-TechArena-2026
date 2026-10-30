# Discoverer round 6 follow-up: split the twin's perfect-exposure ceiling (+0.0073 global over the Q11-form estimate)
# into the user side (true pi_u, e_u) and the item side (true groups, true f), the group part vs the within-group part,
# and the eval-volume point (estimated exposure from all 7 train days of impressions + val slates, label-free).
# Reuses r6_cmp.py up to its step-3 marker (features, estimator code), then runs extra twin arms.
import os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_cmp.py'), encoding='utf8').read()
cut = src.index('# ================================================================== step 3')
os.environ.setdefault('R_DRAWS', '6')
exec(compile(src[:cut], 'r6_cmp_prefix', 'exec'))

F, Z, aux, A = FT['twin']; W = worlds['twin']; C = W['C']; Cv = C[vev]
Xt = stack(F, CAND); Zt = Z; Pt_true = W['p'][vev].astype(np.float64)
draws = [W['Y'][vev]] + [draw_labels(Pt_true) for _ in range(5)]
def ev_arm(F2, tag):
    X = stack(F2, CAND); out = []
    for Yd in draws:
        P = crossfit(X, Zt, Yd); out.append((AUC(Yd.ravel(), P.ravel()), np.nanmean(ev_within(P, Yd)), AUC(Yd.any(1), P.sum(1))))
    m = np.mean(out, 0); log(f'{tag:55s} global {m[0]:.5f} within {m[1]:.5f} has {m[2]:.5f}'); return m
lt = lab_true[Cv]; E_true = TR['E']; LPI = TR['LPI']; PI = TR['PI'].astype(np.float64); pg_t = TR['pg']
pe = np.flatnonzero(ets < C4)
Iu = np.r_[np.repeat(eu[pe], 10), np.repeat(U, 10)]; Ii = np.r_[C[pe].ravel(), Cv.ravel()]
# estimated groups (as in features()) to build the user-truth arm in the estimated label space
G4, lab4, ni4 = basis(Iu, Ii); m4 = group_means(G4, lab4, ni4.astype(float)); l4 = np.maximum(lab4, 0)
cont = np.zeros((K, K)); np.add.at(cont, (lab_true[Ii], l4[Ii]), 1); Pgh = cont / cont.sum(1, keepdims=True)   # P(ghat | g)
pi_hat_space = PI @ Pgh; pgh = np.bincount(l4[Ii], minlength=K) / len(Ii)
log(f'label agreement: share of impressions whose estimated cluster is the modal one for its true group {(cont.max(1).sum() / cont.sum()):.3f}')
base = ev_arm(F, 'estimator (Q11-form exposure)')
# user side: true pi_u, e_u; item side estimated
Fu = dict(F, lpi=np.log(pi_hat_space[U[:, None], l4[Cv]] / pgh[l4[Cv]]))
ev_arm(Fu, 'user truth: true pi_u (mapped to estimated groups)')
# item side: true groups and true f; user side estimated from the same impressions (counts by true group, mean true f)
nug = np.bincount(Iu * K + lab_true[Ii], minlength=NU * K).reshape(NU, K).astype(float); pgt = nug.sum(0) / nug.sum()
pih = (nug + 5 * pgt) / (nug.sum(1, keepdims=True) + 5); Eh = unit(user_sum(Iu, Ii, TR['G'])).astype(F32)
mgt = TR['mg']; Gt = TR['G']
Fi = dict(F, lpi=np.log(pih[U[:, None], lt] / pgt[lt]), grp=np.einsum('bd,bkd->bk', Eh[U], mgt[lt]),
          win=np.einsum('bd,bkd->bk', Eh[U], Gt[Cv] - mgt[lt]))
ev_arm(Fi, 'item truth: true groups + f, estimated pi_u / e_u')
# group part only true / within part only true
ev_arm(dict(F, lpi=LPI[U[:, None], lt].astype(float), grp=np.einsum('bd,bkd->bk', E_true[U], mgt[lt])), 'true group part (pi_u, e.m_g), est. within part')
ev_arm(dict(F, win=np.einsum('bd,bkd->bk', E_true[U], Gt[Cv] - mgt[lt])), 'true within-group part only')
ev_arm(dict(F, lpi=LPI[U[:, None], lt].astype(float), grp=np.einsum('bd,bkd->bk', E_true[U], mgt[lt]),
            win=np.einsum('bd,bkd->bk', E_true[U], Gt[Cv] - mgt[lt])), 'all exposure true')
# eval-volume proxy: estimate exposure from ALL train impressions of other users + own pre-C4 + own slate
# (own post-C4 rows excluded, the Q15 rule), i.e. stronger item factors at the same user volume
own_post = np.isin(eu, U) & (ets >= C4)
keep = ~own_post
Iu2 = np.r_[np.repeat(eu[keep], 10), np.repeat(U, 10)]; Ii2 = np.r_[C[keep].ravel(), Cv.ravel()]
G5, lab5, ni5 = basis(Iu2, Ii2); m5 = group_means(G5, lab5, ni5.astype(float)); l5 = np.maximum(lab5, 0)
E5 = unit(user_sum(Iu, Ii, G5)).astype(F32)
nug5 = np.bincount(Iu * K + l5[Ii], minlength=NU * K).reshape(NU, K).astype(float); pg5 = nug5.sum(0) / nug5.sum()
pih5 = (nug5 + 5 * pg5) / (nug5.sum(1, keepdims=True) + 5)
ev_arm(dict(F, lpi=np.log(pih5[U[:, None], l5[Cv]] / pg5[l5[Cv]]), grp=np.einsum('bd,bkd->bk', E5[U], m5[l5[Cv]]),
            win=np.einsum('bd,bkd->bk', E5[U], G5[Cv] - m5[l5[Cv]])), 'Q15-style global item basis (own later rows excluded)')
# the same Q15 arm on REAL data (labels real): does the twin predict the real gain?
Fr, Zr_, auxr, Ar_ = FT['real']; Cr = worlds['real']['C']; Cvr = Cr[vev]; Yr = worlds['real']['Y'][vev]
Ir_u = np.r_[np.repeat(eu[keep], 10), np.repeat(U, 10)]; Ir_i = np.r_[Cr[keep].ravel(), Cvr.ravel()]
Iur = np.r_[np.repeat(eu[pe], 10), np.repeat(U, 10)]; Iir = np.r_[Cr[pe].ravel(), Cvr.ravel()]
G6, lab6, ni6 = basis(Ir_u, Ir_i); m6 = group_means(G6, lab6, ni6.astype(float)); l6 = np.maximum(lab6, 0)
E6 = unit(user_sum(Iur, Iir, G6)).astype(F32)
nug6 = np.bincount(Iur * K + l6[Iir], minlength=NU * K).reshape(NU, K).astype(float); pg6 = nug6.sum(0) / nug6.sum()
pih6 = (nug6 + 5 * pg6) / (nug6.sum(1, keepdims=True) + 5)
Fr6 = dict(Fr, lpi=np.log(pih6[U[:, None], l6[Cvr]] / pg6[l6[Cvr]]), grp=np.einsum('bd,bkd->bk', E6[U], m6[l6[Cvr]]),
           win=np.einsum('bd,bkd->bk', E6[U], G6[Cvr] - m6[l6[Cvr]]))
for nm, FF in (('real estimator', Fr), ('real Q15-style basis', Fr6)):
    P = crossfit(stack(FF, CAND), Zr_, Yr)
    log(f'{nm:55s} global {AUC(Yr.ravel(), P.ravel()):.5f} within {np.nanmean(ev_within(P, Yr)):.5f} has {AUC(Yr.any(1), P.sum(1)):.5f}')
guard('end')
