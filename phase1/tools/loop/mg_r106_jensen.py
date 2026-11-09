# R106 Jensen-gap column (magpie): J_e = E_s[P_any] - P_any(u_bar) per event from the f24 posterior (plain f24: c 3.5, no tempering),
# std-ed, the same value on the event's 10 rows. Stats come from mg_r101_f24pp.py (val; ARMS=f24 -> OUTD/r106_evstats.npz, events
# in pool order) and mg_r101_f24pp_ev.py (final -> OUTD/r106_evstats_ev.npz, eval event index).
#   MODE=val  OUTD=box/work/r101 OUT=box/work/r106/r106_va.npy python tools/loop/mg_r106_jensen.py   (pool va_rowidx order)
#   MODE=final OUTD=box/work/r101 OUT=box/work/r106/r106_ev.npy python tools/loop/mg_r106_jensen.py  (eval.npz row order)
import os, numpy as np
MODE = os.environ.get('MODE', 'val'); OUTD = os.environ.get('OUTD', 'work_c5/r101'); D_ = os.environ.get('DATA_DIR', 'data')
if MODE == 'val':
    S = np.load(f'{OUTD}/r106_evstats.npz'); J = S['pbar'] - S['plug']; col = np.repeat(J, 10)
else:
    S = np.load(f'{OUTD}/r106_evstats_ev.npz'); J = S['pbar'] - S['plug']; E = np.load(f'{D_}/eval.npz'); col = J[E['r_ev']]   # eval.npz row order
col = ((col - col.mean()) / col.std()).astype(np.float32)
out = os.environ.get('OUT', f'work_c5/r106_jensen_{MODE}.npy'); os.makedirs(os.path.dirname(out) or '.', exist_ok=True); np.save(out, col)
print(f'{MODE}: {len(J):,} events -> {len(col):,} rows -> {out}; J mean {J.mean():+.5f} sd {J.std():.5f}')
