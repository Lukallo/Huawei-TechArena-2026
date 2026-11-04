#!/usr/bin/env python3
"""raymond_transfer.py: public-transfer estimate for a candidate column (tyler 16:51 method) + independent val read.

(A) VAL READ (released files on this box): python3 raymond_transfer.py val COL.npy [--g 0.025 | --grid] [--base P5|RAY] [--demean] [--reps 3]
    COL = one float per pool row (479,090, va_rowidx order). Column is winsorised 0.1/99.9 and standardised (val constants) unless --raw;
    --demean removes the event mean first (within-event column). Prints, per g: val net (std / delay-w / activity-w), event-shuffle cost
    (distribution kept, information destroyed; mean of reps), gross = net - cost, and the k·g² bar (net >= 2*|cost|).
(B) PUBLIC ESTIMATE from posted numbers: python3 raymond_transfer.py est --val-gross G --cost C --d6-gross D [--f-noise 0.1]
    eval info = f_d6 * G with f_d6 = D / G; public net = info - |C|; range from f_d6 ± f-noise and cost ± 30 %.
    Calibration on record: P9 bundle val gross +516, cost -211, d6 gross +168 -> f_d6 0.33; public info +180 -> f_pub 0.35 (within 7 %).
    NOT valid for model-derived within-event posteriors (J6: f_d6 1.5 but public rho -0.9): quote the family's public anchors instead.
"""
import sys, argparse, numpy as np
D = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/93630c4e-03df-5123-bdc0-719cecb22412/scratchpad/dl2/'

def est(G, C, Dd, fn=0.1):
    f = Dd / G if G else float('nan'); C = abs(C)
    cen = f * G - C; lo = (f - fn) * G - 1.3 * C; hi = (f + fn) * G - 0.7 * C
    print(f'val gross {G:+.0f}, cost {-C:+.0f}, d6 gross {Dd:+.0f} -> f_d6 {f:.2f}; eval info {f*G:+.0f}; PUBLIC net vs base {cen:+.0f}e-6 (range {lo:+.0f}..{hi:+.0f}); leg-5 bar on val: net {G-C:+.0f} vs 2*cost {2*C:.0f} -> {"PASS" if G-C >= 2*C else "FAIL"}')
    return cen

def val(args):
    y = np.load(D + 'box_pool.npz')['y_va'].astype(np.int8); n = len(y)
    p5 = np.load(D + 'box2_PROBE_P5_va.npy'); p9 = np.load(D + 'box2_PROBE_P9_va.npy').astype(float)
    base = p5 if args.base == 'P5' else p5 + 0.4 * (p9 - p5)
    dw = np.load(D + 'vincent_delayw_va.npy'); aw = np.load(D + 'butch_actw4d_fine_va.npy')
    def auc(s, w=None):
        o = np.argsort(s, kind='stable'); yy = y[o]; ww = np.ones(n) if w is None else w[o]
        wpos = ww * yy; wneg = ww * (1 - yy); cneg = np.cumsum(wneg) - wneg
        return (wpos * cneg).sum() / (wpos.sum() * wneg.sum())
    c = np.load(args.col).astype(float).ravel(); assert len(c) == n, len(c)
    c = np.nan_to_num(c, nan=np.nanmedian(c))
    if args.demean: c = (c.reshape(-1, 10) - c.reshape(-1, 10).mean(1, keepdims=True)).ravel()
    if not args.raw:
        lo, hi = np.percentile(c, [0.1, 99.9]); c = np.clip(c, lo, hi); c = (c - c.mean()) / c.std()
    b0, bd, ba = auc(base), auc(base, dw), auc(base, aw)
    print(f'base {args.base} AUC {b0:.6f}; column: within-event sd {(c.reshape(-1,10)-c.reshape(-1,10).mean(1,keepdims=True)).std():.3f}, event-mean sd {c.reshape(-1,10).mean(1).std():.3f}, corr with base {np.corrcoef(c, base)[0,1]:+.3f}')
    rng = np.random.default_rng(0)
    gs = [args.g] if args.g is not None else [0.0125, 0.025, 0.0375, 0.05, 0.075, 0.1]
    for g in gs:
        net = (auc(base + g * c) - b0) * 1e6; ndw = (auc(base + g * c, dw) - bd) * 1e6; naw = (auc(base + g * c, aw) - ba) * 1e6
        costs = []
        for _ in range(args.reps):
            cb = c.reshape(-1, 10).copy(); cb = cb[rng.permutation(cb.shape[0])]          # event shuffle (keeps within-event structure)
            costs.append((auc(base + g * cb.ravel()) - b0) * 1e6)
        cost = np.mean(costs); print(f'  g {g:.4f}: net {net:+7.1f} / delay-w {ndw:+7.1f} / act-w {naw:+7.1f}   event-shuffle cost {cost:+7.1f} (sd {np.std(costs):.1f})   gross {net-cost:+7.1f}   leg-5 (net >= 2|cost|): {"PASS" if net >= 2*abs(cost) else "FAIL"}')

if __name__ == '__main__' and not (len(sys.argv) > 1 and sys.argv[1] == 'd6'):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd')
    v = sub.add_parser('val'); v.add_argument('col'); v.add_argument('--g', type=float); v.add_argument('--base', default='P5'); v.add_argument('--demean', action='store_true'); v.add_argument('--raw', action='store_true'); v.add_argument('--reps', type=int, default=3)
    e = sub.add_parser('est'); e.add_argument('--val-gross', type=float, required=True); e.add_argument('--cost', type=float, required=True); e.add_argument('--d6-gross', type=float, required=True); e.add_argument('--f-noise', type=float, default=0.1)
    a = ap.parse_args()
    if a.cmd == 'val': val(a)
    else: est(a.val_gross, a.cost, a.d6_gross, a.f_noise)

# ---- d6 leg (fresh events, P5-like base rebuilt by raymond_d6base.py: AUC 0.844194 == box3 / angel) ----
# usage: python3 raymond_transfer.py d6 COL_d6.npy --g 0.025 [--demean] [--raw] [--reps 3]     (COL in box5_d6_rows order, 351,380 rows)
def d6(args):
    base = np.load(D + 'd6_base.npy'); fresh = np.load(D + 'd6_fresh.npy'); y = np.load(D + 'box5_d6_y.npy').astype(np.int8); n = len(y)
    def auc(s, m=fresh):
        s = s[m]; yy = y[m]; o = np.argsort(s, kind='stable'); yy = yy[o]; neg = 1 - yy; cneg = np.cumsum(neg) - neg; return (yy * cneg).sum() / (yy.sum() * neg.sum())
    c = np.load(args.col).astype(float).ravel(); assert len(c) == n, len(c); c = np.nan_to_num(c, nan=np.nanmedian(c))
    if args.demean: c = (c.reshape(-1, 10) - c.reshape(-1, 10).mean(1, keepdims=True)).ravel()
    if not args.raw:
        lo, hi = np.percentile(c, [0.1, 99.9]); c = np.clip(c, lo, hi); c = (c - c.mean()) / c.std()
    b0 = auc(base); rng = np.random.default_rng(0)
    gs = [args.g] if args.g is not None else [0.0125, 0.025, 0.0375, 0.05]
    for g in gs:
        net = (auc(base + g * c) - b0) * 1e6
        costs = [(auc(base + g * c.reshape(-1, 10)[rng.permutation(n // 10)].ravel()) - b0) * 1e6 for _ in range(args.reps)]
        print(f'  d6 fresh g {g:.4f}: net {net:+7.1f}  cost {np.mean(costs):+7.1f} (sd {np.std(costs):.1f})  gross {net-np.mean(costs):+7.1f}')

if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'd6':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('col'); ap.add_argument('--g', type=float); ap.add_argument('--demean', action='store_true'); ap.add_argument('--raw', action='store_true'); ap.add_argument('--reps', type=int, default=3)
    d6(ap.parse_args())
