# magpie cycle 4: convert the twin v3 output (work_c4/twin3/twin.npz) into the pipeline data format
# (train.npz / eval.npz / meta.npz in work_c4/twin3) so build_ft.py / pipeline.py can run with DATA_DIR=work_c4/twin3.
# Histories are the twin's own visible last-20 click lists (warm-up pseudo clicks + simulated clicks, processing order
# = (user, ts, event index) as in the simulator). eval.npz is a one-event dummy with an empty history (the twin has no
# eval period; the real eval histories must NOT enter the twin's click log).
# Run from the magpie root: python -P tools/loop/mg_c4_twin3_fmt.py
import os, sys, shutil, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_c4_twin3_common import T0, DAY, NU, NI, rep_flags

OUT = os.environ.get('TWIN_OUT', 'work_c4/twin3')
CUT = int(os.environ.get('TWIN_CUT', T0 + 7 * DAY)); assert CUT >= T0 + 4 * DAY, 'R172 fmt: cut >= C4'
T = np.load('data/train.npz')
ncut = int(np.searchsorted(T['e_ts'].astype(np.int64), CUT))
eu = T['e_user'][:ncut].astype(np.int64); ets = T['e_ts'][:ncut].astype(np.int64); etb = T['e_tb'][:ncut]; edt = T['e_dt'][:ncut]; nE = ncut
Z = np.load(f'{OUT}/twin.npz')
C, y, rep = Z['C'], Z['y'].astype(np.int8), Z['rep']
Wu, Wts, wclk = Z['Wu'].astype(np.int64), Z['Wts'].astype(np.int64), Z['wclk'].astype(np.int32)
assert C.shape == (nE, 10) and (y.sum(1) <= 1).all()

# per-user click sequence in simulator processing order: warm clicks (sorted by ts) then simulated clicks by (ts, ev)
hit = np.flatnonzero(y.any(1)); citem = C[hit, y[hit].argmax(1)]
su = np.r_[Wu, eu[hit]]; sts = np.r_[Wts, ets[hit]]; sit = np.r_[wclk, citem]
sph = np.r_[np.zeros(len(Wu), np.int64), np.ones(len(hit), np.int64)]       # phase: warm before sim
sev = np.r_[np.zeros(len(Wu), np.int64), hit]
o = np.lexsort((sev, sts, sph, su)); su, sts, sit, sev, sph = su[o], sts[o], sit[o], sev[o], sph[o]
ustart = np.searchsorted(su, np.arange(NU)); nW = np.bincount(Wu, minlength=NU)

# clicks strictly before event e (ts < e_ts; same-ts events do not see each other, as in the real data)
BIG = np.int64(1) << 40
ck = np.sort(su.astype(np.int64) * BIG + sts.astype(np.int64))
base = eu.astype(np.int64) * BIG
nb = np.searchsorted(ck, base + ets.astype(np.int64), side='left') - np.searchsorted(ck, base, side='left')
end = ustart[eu] + nb; L = np.minimum(nb, 20); start = end - L   # nb already counts warm + simulated clicks strictly before e_ts
h_off = np.r_[0, np.cumsum(L)].astype(np.int64)
idx = np.repeat(start, L) + (np.arange(h_off[-1]) - np.repeat(h_off[:-1], L))
h_item = sit[idx].astype(np.int32); h_ts = sts[idx].astype(np.int64)
assert (su[idx] == np.repeat(eu, L)).all()
assert (h_ts < np.repeat(ets, L)).all(), 'history entry not strictly before its event'
r2, _ = rep_flags(C, h_off, h_item)
print(f'rep flag agreement with the simulator: {(r2 == rep).mean():.6f}; repeat share {rep.mean():.4f}')
assert (r2 == rep).mean() > 0.9999

np.savez(f'{OUT}/train.npz', r_ev=np.repeat(np.arange(nE, dtype=np.int32), 10), r_user=np.repeat(eu, 10).astype(np.int32),
         r_item=C.ravel().astype(np.int32), e_user=eu.astype(np.int32), e_ts=ets, e_tb=etb, e_dt=edt,
         h_off=h_off, h_item=h_item, h_ts=h_ts, r_click=y.ravel())
np.savez(f'{OUT}/eval.npz', r_ev=np.zeros(10, np.int32), r_user=np.zeros(10, np.int32), r_item=np.arange(10, dtype=np.int32),
         e_user=np.zeros(1, np.int32), e_ts=np.array([T0 + 8 * DAY], np.int64), e_tb=T['e_tb'][:1], e_dt=T['e_dt'][:1],
         h_off=np.zeros(2, np.int64), h_item=np.zeros(0, np.int32), h_ts=np.zeros(0, np.int64),
         r_rowid=np.array([f'dummy{k}' for k in range(10)]))
shutil.copy('data/meta.npz', f'{OUT}/meta.npz')
print(f'wrote {OUT}/train.npz ({nE:,} events, {h_off[-1]:,} history rows), dummy eval.npz, meta.npz')
