# R102 (magpie): per-user beta-binomial has-click rate as an EVENT-level offset column (same value on the event's 10 rows).
# q_e = (a + sum_{e' < cut, same user} w hc_e') / (a + b + sum w), w = exp(-(t_e - t_e') / TAU h) (TAU 0 = no decay);
# (a, b) = population beta prior by method of moments on users with >= 5 events < cut (excess variance). z_e = probit(q_e), std-ed.
# MODE=val: rows = pool val rows (POOL va_rowidx order), cut C4.  MODE=final: rows = eval.npz rows (file order), cut C7 (all train
# events), each eval event scored from train events only (no eval labels exist).  Leak-free: labels of events < cut only.
#   MODE=val|final TAU=0 OUT=<npy> python tools/loop/mg_r102_bb.py
# MODE=rows (R117 training frames): ROWS=<npy of train row indices, any order, 10 per event> CUT=<unix ts> -> column in ROWS order,
#   standardised with the SAME mean / sd as the MODE=val column (so 0.02 * col means the same offset as P4's R102 term).
import os, numpy as np
from scipy.stats import norm
T0, DAY, NU = 1737331200, 86400, 54456
MODE = os.environ.get('MODE', 'val'); TAU = float(os.environ.get('TAU', 0)); D_ = os.environ.get('DATA_DIR', 'data')
CUT = int(os.environ['CUT']) if MODE == 'rows' else T0 + (4 if MODE == 'val' else 7) * DAY
T = np.load(f'{D_}/train.npz'); e_ts, e_user = T['e_ts'], T['e_user'].astype(np.int64)
o = np.argsort(T['r_ev'], kind='stable'); hc = T['r_click'][o].reshape(-1, 10).max(1).astype(float)
pre = np.flatnonzero(e_ts < CUT); n = np.bincount(e_user[pre], minlength=NU).astype(float); k = np.bincount(e_user[pre], weights=hc[pre], minlength=NU)
ok = n >= 5; r = k[ok] / n[ok]; m_, v_ = r.mean(), r.var() - np.mean(r * (1 - r) / n[ok]); s = m_ * (1 - m_) / max(v_, 1e-4) - 1; a, b = m_ * s, (1 - m_) * s
if MODE == 'rows':
    RR = np.load(os.environ['ROWS']).astype(np.int64).ravel(); sev = T['r_ev'][RR]; su, st = e_user[sev], e_ts[sev]
    assert (st >= CUT).all(), 'ROWS must be events at or after CUT'
elif MODE == 'val':
    ri = np.load(os.environ.get('POOL', 'C:/Users/luka/magpie_pool/pool_r6_rg.npz'))['va_rowidx']; sev = T['r_ev'][ri][::10]; su, st = e_user[sev], e_ts[sev]; rep = 10
else:
    E = np.load(f'{D_}/eval.npz'); su, st = E['e_user'].astype(np.int64), E['e_ts']; oe = np.argsort(E['r_ev'], kind='stable')
    assert (E['r_ev'][oe].reshape(-1, 10) == np.arange(len(st))[:, None]).all()
srt = np.argsort(e_user[pre], kind='stable'); pu, pt, ph = e_user[pre][srt], e_ts[pre][srt], hc[pre][srt]; up = np.searchsorted(pu, np.arange(NU + 1))
q = np.empty(len(su))
for j, (u, t) in enumerate(zip(su, st)):
    sl = slice(up[u], up[u + 1]); w = np.exp(-(t - pt[sl]) / 3600. / TAU) if TAU > 0 else np.ones(up[u + 1] - up[u])
    q[j] = (a + (w * ph[sl]).sum()) / (a + b + w.sum())
z = norm.ppf(q)
if MODE == 'rows':
    col = z   # one value per row (its event's user rate)
elif MODE == 'val':
    col = np.repeat(z, 10)
else:   # eval.npz row order: row r belongs to event E['r_ev'][r]
    col = z[E['r_ev']]
if MODE == 'rows':   # standardise with the val column's constants (pool val rows at C4)
    mu_ref, sd_ref = float(os.environ.get('REF_MU', 'nan')), float(os.environ.get('REF_SD', 'nan'))
    assert np.isfinite(mu_ref) and np.isfinite(sd_ref), 'set REF_MU / REF_SD = the raw-probit mean / sd printed by MODE=val'
    col = ((col - mu_ref) / sd_ref).astype(np.float32)
else:
    print(f'raw probit column: REF_MU {col.mean():.6f} REF_SD {col.std():.6f}')
    col = ((col - col.mean()) / col.std()).astype(np.float32)
out = os.environ.get('OUT', f"work_c5/r102_bb_{MODE}_tau{int(TAU)}.npy"); np.save(out, col)
print(f'{MODE}: cut {CUT}, prior a {a:.2f} b {b:.2f} (mean {m_:.4f}); {len(su):,} events -> {len(col):,} rows -> {out}')
