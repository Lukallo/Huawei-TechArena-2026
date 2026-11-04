#!/usr/bin/env python3
"""ZFIX test: jb015bu03 unfixed (u) vs val-fixed+capped z (f), 3 IS seeds averaged (mean predictive p, then std log), as SWAP for f24 on
VAL (base P5 - 0.07 fm_f24) and D6 (box5 family + 0.02 R102 + 0.034 W6b), g per train half (grid 0..0.5), with the top-decile contribution."""
import glob, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('D', '/home/user/Huawei-TechArena-2026/docs/LOOP_wolf/diag/wolf_swapdecile.py')
src = open(spec.origin).read().split('# VAL')[0]; D = {}; exec(src, D)
D['GR'] = np.round(np.arange(0, 0.501, 0.01), 3)
from scipy.stats import norm, rankdata
std = D['std']; T = D['T']; T0, DAY = D['T0'], D['DAY']
def avg(d):
    fs = sorted(glob.glob(f'/home/user/work/zf/{d}/r101_raw_*_p.npy')); p = np.mean([np.load(f).astype(float) for f in fs], 0); return std(np.log(p + 1e-12)), len(fs)
Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = Z['va_rowidx']; yv = Z['y_va'].astype(np.int8)
ev4 = D['evid'](T0 + 4 * DAY); uv = T['r_user'][ri].astype(np.int64); cutp = np.quantile(ev4[uv[::10]], np.linspace(0.1, 0.9, 9))
P5 = np.load('/home/user/br/box2_PROBE_P5_va.npy'); F = np.load('/home/user/br/fm_f24_va.npy').astype(float)
for fx in ('u', 'f'):
    c, n = avg(f'va_{fx}'); D['side'](f'VAL jb015bu03 [{fx}] ({n} seeds) vs fm_f24', P5 - 0.07 * F, std(F), c, yv, ev4[uv], cutp)
rd = np.load('/home/user/br/d6/box5_d6_rows.npy'); yd = T['r_click'][rd].astype(np.int8); ud = T['r_user'][rd].astype(np.int64); ev6 = D['evid'](T0 + 6 * DAY)
b = np.load('/home/user/br/d6/box5_d6_base_va.npy').astype(float).ravel(); b0 = norm.ppf(rankdata(b) / (len(b) + 1)) + 0.02 * std(np.load('/home/user/br/d6m/magpie_d6_r102.npy').astype(float)) + 0.034 * std(np.load('/home/user/work/out/wolf_w6b_d6.npy').astype(float))
f6 = std(np.load('/home/user/br/d6m/magpie_d6_f24.npy').astype(float))
for fx in ('u', 'f'):
    c, n = avg(f'd6_{fx}'); D['side'](f'D6 jb015bu03 [{fx}] ({n} seeds) vs magpie_d6_f24', b0, f6, c, yd, ev6[ud], cutp)
