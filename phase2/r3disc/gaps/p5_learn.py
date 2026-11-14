"""Probe 5: learned ranker over the user's seen items (entry-level GBM / logistic on clicked slates).
A) realised round 2 (history = feedback): train user-half 0 -> test half 1 and vice versa (exact on-slate).
B) transfer = what round 3 would do: train on round-2 rows BEFORE day T with history = feedback (labels known at T),
   apply to rows >= T with history = feedback + round-2 events < T."""
import pickle, sys, warnings
from cand import *
from rules import *
import lightgbm as lgb
warnings.filterwarnings('ignore')
fi = {f: k for k, f in enumerate(FEATS)}
BASE = ['n', 'n_old', 'n_last', 'shows', 'miss', 'since', 'skips', 'blank', 'age_last', 'age_show', 'h2h_w', 'h2h_l', 'is_mode', 'share',
        'rate', 'last_rank', 'gclk', 'gctr']


def xmat(r, scale_free=False):
    F = r['F']
    if not len(F): return np.zeros((0, 1))
    X = F[:, [fi[f] for f in BASE]]
    n = F[:, fi['n']]; miss = F[:, fi['miss']]; im = int(np.argmax(F[:, fi['is_mode']])) if F[:, fi['is_mode']].any() else int(np.argmax(n))
    rel = np.c_[n - n[im], miss - miss[im], F[:, fi['since']] - F[im, fi['since']], F[:, fi['rate']] - F[im, fi['rate']],
                n / max(n[im], 1), (n + 1) / (F[:, fi['shows']] + 4), (-n).argsort().argsort(),
                np.full(len(n), n[im]), np.full(len(n), miss[im]), np.full(len(n), F[im, fi['since']]), np.full(len(n), (n > 0).sum()),
                np.full(len(n), F[0, fi['utot']])]
    return np.c_[X, rel]


def train(RS, mask, kind='gbm'):
    Xs = []; ys = []
    for k, r in enumerate(RS):
        if not mask[k] or not len(r['F']): continue
        X = xmat(r); sl = set(r['slate'])
        on = np.array([i in sl for i in r['cands']])
        if not on.any(): continue
        Xs.append(X[on]); ys.append(np.array([i == r['win'] for i in r['cands']])[on])
    X = np.vstack(Xs); y = np.concatenate(ys).astype(int)
    return lgb.train(dict(objective='binary', learning_rate=0.06, num_leaves=15, min_data_in_leaf=80, lambda_l2=1.0, seed=0, verbose=-1, num_threads=4), lgb.Dataset(X, y), num_boost_round=200)


def mkpick(m, margin=0.0):
    def pick(r):
        F = r['F']
        if not len(F): return None
        p = m.predict(xmat(r))
        p = np.where(F[:, fi['n']] > 0, p, -1)
        k = int(np.argmax(p))
        if margin and r['mode'] is not None:
            km = r['cands'].index(r['mode'])
            if p[k] - p[km] < margin: k = km
        return r['cands'][k]
    return pick


def line(nm, RS, pick, mask, base, B):
    e = evaluate(RS, pick, mask=mask); dpt, dse = B.diff(e['wv'], base['wv'], mask)
    dif = np.array([bool(mask[k]) and pick(r) != r['mode'] for k, r in enumerate(RS)]); don = dif & (e['ov'] == 1)
    print(f'{nm:>34} on {e["on"]:5.1f}  win|on {e["win_on"]:6.2f}  LB {e["lb"]:6.2f}  dLB {dpt:+6.2f} ({dse:.2f})  differs {dif.sum() / max(mask.sum(), 1) * 100:5.1f}%, '
          f'of which on-slate {don.sum() / max(dif.sum(), 1) * 100:5.1f}%: rule {e["wv"][don].mean() * 100:5.1f} vs mode {base["wv"][don].mean() * 100:5.1f}')
    return e


RL = all_rules()
hand = ['n - 0.1*miss', 'n - 0.2*miss', 'h2h: n + (beat-lost vs mode)', 'n/(1+0.25*since)', 'n - 0.25*skips']
print('=== A) realised round 2, history = feedback; GBM trained on the other user half')
RS = pickle.load(open(f'{HERE}/rs_r2.pkl', 'rb'))
warm = np.array([r['seg'] == 'warm' for r in RS]); half = np.array([r['half'] for r in RS]); B = Boot(np.array([r['user'] for r in RS]))
for h in (0, 1):
    m = train(RS, warm & (half != h)); mask = warm & (half == h)
    base = evaluate(RS, mk(RL['mode2 (n, recent)']), mask=mask)
    print(f'test half {h}: rows {mask.sum()}, mode2 LB {base["lb"]:.2f}')
    for mg in (0, 0.03, 0.06, 0.1): line(f'GBM margin {mg}', RS, mkpick(m, mg), mask, base, B)
    for nm in hand: line(nm, RS, mk(RL[nm]), mask, base, B)
MFULL = train(RS, warm)
pickle.dump(MFULL, open(f'{HERE}/gbm_r2_full.pkl', 'wb'))
RS0 = RS
print('\n=== B) transfer (round-3 procedure inside round 2)')
for T in (1, 2, 3):
    tr = np.array([r['seg'] == 'warm' and r['day'] < T for r in RS0])
    m = train(RS0, tr)
    RE = pickle.load(open(f'{HERE}/rs_emu{T}.pkl', 'rb'))
    mask = np.array([r['seg'] == 'warm' for r in RE]); Bb = Boot(np.array([r['user'] for r in RE]))
    base = evaluate(RE, mk(RL['mode2 (n, recent)']), mask=mask)
    print(f'T = day {T}: train rows {tr.sum()} (days < T, hist = feedback), test warm rows {mask.sum()} (hist = feedback + r2 < T), mode2 LB {base["lb"]:.2f}')
    for mg in (0, 0.03, 0.06, 0.1): line(f'GBM(transfer) margin {mg}', RE, mkpick(m, mg), mask, base, Bb)
    # in-regime upper reference: train on the other user half of the same emulated regime
    hf = np.array([r['half'] for r in RE]); wv = np.zeros(len(RE)); ov = np.zeros(len(RE))
    for h in (0, 1):
        mm = train(RE, mask & (hf != h)); e = evaluate(RE, mkpick(mm, 0.03), mask=mask & (hf == h)); wv += e['wv']; ov += e['ov']
    dpt, dse = Bb.diff(wv, base['wv'], mask)
    print(f'{"GBM in-regime cross-half m0.03":>34} on {ov[mask].mean() * 100:5.1f}  LB {wv[mask].mean() * 100:6.2f}  dLB {dpt:+6.2f} ({dse:.2f})   [not available a priori: reference only]')
    for nm in hand: line(nm, RE, mk(RL[nm]), mask, base, Bb)
