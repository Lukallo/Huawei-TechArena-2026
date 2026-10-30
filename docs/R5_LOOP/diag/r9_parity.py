# Discoverer round 9 (audit): train/eval feature parity. For every cached column, compare the eval rows (cutoff day 7)
# with the final cache's training blocks (cutoffs 1..6), and the VAL_DAY=4 rows with the val cache's blocks (1..3).
# Only first events with delay < 24 h are used everywhere (composition-matched); 10% user subsample.
# A code-path mismatch shows up as an eval jump off the block trend that val doesn't have.
import numpy as np
DAY, T0 = 86400, 1737331200
T = dict(np.load('data/train.npz')); E = dict(np.load('data/eval.npz'))
r_ts = T['e_ts'][T['r_ev']]
usel = lambda u: (u.astype(np.int64) * 2654435761 % 1000003) % 100 < 10


def first_mask(R, D, ts, c):
    ev = D['r_ev'][R]; u = D['e_user'][ev]
    # first event of the user at/after c among ALL events of D (not only cached rows)
    m = np.where(D['e_ts'] >= c)[0]; _, f = np.unique(D['e_user'][m], return_index=True)
    isf = np.zeros(len(D['e_ts']), bool); isf[m[f]] = True
    return isf[ev] & (ts - c < DAY) & usel(u)


def blocks(R):
    ets = r_ts[R]; blk = np.zeros(len(R), int)
    for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
        blk[s:] = b + 1
    return blk


def stats(X, idx):
    A = np.asarray(X[np.sort(idx)], dtype=np.float64)
    return np.nanmedian(A, 0), np.nanpercentile(A, 75, 0) - np.nanpercentile(A, 25, 0), np.isnan(A).mean(0), A


out = {}
for tag, pre, nb in (('val', 'data/spec/pt2tsn24_', 3), ('eval', 'data/final_', 6)):
    cols = open(pre + 'cols.txt').read().split()
    Xtr = np.load(pre + 'Xtr.npy', mmap_mode='r'); Rtr = np.load(pre + 'Rtr.npy'); blk = blocks(Rtr)
    meds = []
    for d in range(1, nb + 1):
        c = T0 + d * DAY; ii = np.flatnonzero(blk == d)
        ii = ii[first_mask(Rtr[ii], T, r_ts[Rtr[ii]], c)]
        meds.append(stats(Xtr, ii))
    if tag == 'val':
        Xt = np.load(pre + 'Xva.npy', mmap_mode='r'); Rt = np.load(pre + 'Rva.npy'); c = T0 + 4 * DAY
        ii = np.flatnonzero(first_mask(Rt, T, r_ts[Rt], c))
    else:
        Xt = np.load(pre + 'Xev.npy', mmap_mode='r'); Rt = np.load(pre + 'Rev.npy'); c = T0 + 7 * DAY
        ii = np.flatnonzero(first_mask(Rt, E, E['e_ts'][E['r_ev'][Rt]], c))
    tgt = stats(Xt, ii)
    out[tag] = (cols, meds, tgt)
    print(f'{tag}: block rows {[len(m[3]) for m in meds]}, target rows {len(tgt[3])}', flush=True)

cols = out['val'][0]; assert cols == out['eval'][0]
print(f"{'feature':22s} | val: b1 b2 b3 -> TGT (jump z, trend z) | eval: b4 b5 b6 -> TGT (jump z, trend z) | nan va/ev")
rows = []
for j, nm in enumerate(cols):
    r = []
    for tag in ('val', 'eval'):
        _, meds, tgt = out[tag]
        m = np.array([s[0][j] for s in meds]); iqr = max(np.median([s[1][j] for s in meds]), 1e-9)
        trend = (m[-1] - m[-2]) / iqr                       # last block step
        jump = (tgt[0][j] - m[-1]) / iqr                    # target vs last block
        r.append((m, tgt[0][j], jump, trend, tgt[2][j]))
    # anomaly: eval jump minus what val's jump (relative to its trend) would predict
    anom = (r[1][2] - r[1][3]) - (r[0][2] - r[0][3])
    rows.append((abs(anom), nm, r, anom))
rows.sort(key=lambda x: -x[0])
for _, nm, r, anom in rows[:45]:
    (mv, tv, jv, trv, nv), (me, te, je, tre, ne) = r
    print(f"{nm:22s} | {' '.join(f'{x:8.3g}' for x in mv)} -> {tv:8.3g} ({jv:+.2f}, {trv:+.2f}) | "
          f"{' '.join(f'{x:8.3g}' for x in me[-3:])} -> {te:8.3g} ({je:+.2f}, {tre:+.2f}) | {nv:.3f}/{ne:.3f}  anom {anom:+.2f}")
