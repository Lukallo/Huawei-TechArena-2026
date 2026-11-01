# Discoverer round 8, angle 1: train vs target feature shift, VAL (pt2tsn24: cutoffs 1-3 -> day 4) vs FINAL (cutoffs 1-6 -> eval day 7)
# Per feature: single-feature adversarial AUC (target vs train), fraction of target rows above the train p99.5 / below p0.5,
# and the same vs the LAST training cutoff only. Training rows by cutoff: counts, delay, first-event share.
import numpy as np, time
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time(); T0, DAY = 1737331200, 86400
T = np.load('data/train.npz'); E = np.load('data/eval.npz')
r_ev = T['r_ev']; ets = T['e_ts']; eu = T['e_user']
def load(pre, tgt):
    cols = open(f'data/{pre}cols.txt').read().split('\n')
    Xtr = np.load(f'data/{pre}Xtr.npy', mmap_mode='r'); Rtr = np.load(f'data/{pre}Rtr.npy')
    st = 15; Xs = np.asarray(Xtr[::st]); Rs = Rtr[::st]
    Xt = np.load(f'data/{pre}X{tgt}.npy', mmap_mode='r'); Xt = np.asarray(Xt[::3])
    return cols, Xs, Rs, Xt
for pre, tgt, lastc in (('spec/pt2tsn24_', 'va', 3), ('final_', 'ev', 6)):
    cols, Xs, Rs, Xt = load(pre, tgt)
    j = cols.index('hrs_since_cut'); cut = np.round((ets[r_ev[Rs]] - Xs[:, j] * 3600 - T0) / DAY).astype(int)
    print(f'\n=== {pre} train sample {Xs.shape} target {Xt.shape} [{time.time()-t0:.0f}s]')
    for c in np.unique(cut):
        m = cut == c; ev = r_ev[Rs[m]]
        print(f'  cutoff {c}: rows {m.mean():.3f}  delay med {np.median(Xs[m, j]):5.1f} h  p90 {np.percentile(Xs[m, j], 90):5.1f}  h_len {Xs[m, cols.index("h_len")].mean():5.2f}  u_imp {np.median(Xs[m, cols.index("u_imp")]):6.1f}')
    print(f'  TARGET: delay med {np.median(Xt[:, j]):5.1f} p90 {np.percentile(Xt[:, j], 90):5.1f}  h_len {Xt[:, cols.index("h_len")].mean():5.2f}  u_imp {np.median(Xt[:, cols.index("u_imp")]):6.1f}')
    last = cut == lastc
    out = []
    for k, nm in enumerate(cols):
        a, b = Xs[:, k], Xt[:, k]
        if a.std() == 0: continue
        n = min(len(a), len(b), 150000); rng = np.random.default_rng(k)
        ia, ib = rng.choice(len(a), n, False), rng.choice(len(b), n, False)
        adv = AUC(np.r_[np.zeros(n), np.ones(n)], np.r_[a[ia], b[ib]]); adv = max(adv, 1 - adv)
        al = a[last]; nl = min(len(al), n); il = rng.choice(len(al), nl, False)
        advl = AUC(np.r_[np.zeros(nl), np.ones(nl)], np.r_[al[il], b[ib[:nl]]]); advl = max(advl, 1 - advl)
        hi, lo = np.percentile(a, [99.5, 0.5]); oor = ((b > hi) | (b < lo)).mean()
        out.append((adv, advl, oor, nm))
    out.sort(reverse=True)
    print('  feature                 advAUC(all cut)  advAUC(last cut)  frac target outside train [p0.5,p99.5]')
    for adv, advl, oor, nm in out[:30]:
        print(f'  {nm:24s} {adv:.3f}  {advl:.3f}  {oor:.4f}')
    print('  median advAUC over features', np.median([o[0] for o in out]), 'last cut', np.median([o[1] for o in out]))
    del Xs, Xt
print('done', time.time() - t0)
