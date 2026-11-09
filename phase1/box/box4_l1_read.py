#!/usr/bin/env python3
"""box4 L1 / L1-D / S1 READ (box agents own their gates, Marsellus 18:19). ADD of a z-scored column on a base, raymond_transfer.py's
method (same base construction, same winsorise 0.1/99.9 + z, same event-shuffle cost) on the HOUSE HALVES:
  events of the pool split by default_rng(0): rep 0 -> halves 0 / 1, rep 1 -> halves 2 / 3; g from GRID chosen on halves {0, 1}
  (max mean net), then CONFIRM on {2, 3}: std / delay-w (vincent 0cdf0336) / activity-w (butch bd621b61) net, event-shuffle cost
  (3 reps), event-bootstrap P (200), leg 5 = confirm mean net >= 2 |cost|.
  d6: fresh events (not in the C4 pool), base = BASE_D6 (box5_d6_rows order), the selected g, net / cost / bootstrap P.
  cold slice (record): events whose user has <= 2 train events before the cut (C4 val / C6 d6).
BASE=BL22 (default): box5_BL22_va 80d4e368 / box5_BL22_d6 43ad953d (box5 18:24, the counted file's bases); BASE=RAY: P5 + 0.4 (P9 - P5) / box3_RAY_d6_base.
  NAME=x VA=<col va, k24 v_Rva order>@md5 [CTL_VA=<paired control>@md5] D6=<col d6, k24 d6_Rva order>@md5 [CTL_D6=..] [COLDONLY=1]
  python box/box4_l1_read.py
Paired attribution: with CTL_*, every number is also given for (arm ADD) - (control ADD) at the same g.
"""
import hashlib, os
import numpy as np

md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def pinned(s):
    p, want = s.split("@"); got = md5(p); assert got == want, f"md5 {p} {got} != {want}"; return p
R = "box/work/l1/read/"; Q = "../box4_r98/"
GRID = [0.0125, 0.025, 0.0375, 0.05, 0.075, 0.1]
Z = np.load(pinned("adx/pool_rg/pool_r6_rg.npz@26d29863")); y = Z["y_va"].astype(np.int8); vri = Z["va_rowidx"]; n = len(y)
p5 = np.load(pinned("box/work/combo13/box2_PROBE_P5_va.npy@6653aceb")).astype(float); p9 = np.load(pinned(R + "box2_PROBE_P9_va.npy@1e404085")).astype(float)
BASE = os.environ.get("BASE", "BL22"); assert BASE in ("BL22", "RAY")
base = np.load(pinned(R + "box5_BL22_va.npy@80d4e368")).astype(float) if BASE == "BL22" else p5 + 0.4 * (p9 - p5)   # box5 18:24 (B+L22 counted)
print(f"base {BASE}: AUC {((lambda s: (lambda o: ((y[o] * (np.cumsum(1 - y[o]) - (1 - y[o]))).sum() / (y.sum() * (1 - y).sum())))(np.argsort(s, kind='stable')))(base)):.6f}", flush=True)
dw = np.load(pinned(Q + "r174/vincent_delayw_va.npy@0cdf0336")); aw = np.load(pinned(Q + "h33/butch_actw4d_fine_va.npy@bd621b61"))
T = np.load("data/train.npz"); r_ev = T["r_ev"]; e_user = T["e_user"]; e_ts = T["e_ts"]
ev = r_ev[vri]; assert np.all(ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]); E = n // 10
DAY, T0 = 86400, 1737331200


def to_pool(col, rows):   # map a column in cache-row order to pool order (va_rowidx)
    o = np.argsort(rows); i = np.searchsorted(rows[o], vri); assert np.array_equal(rows[o][i], vri), "pool rows missing"; return col[o][i]


def std(c):
    c = np.nan_to_num(c.astype(float), nan=np.nanmedian(c)); lo, hi = np.percentile(c, [0.1, 99.9]); c = np.clip(c, lo, hi); return (c - c.mean()) / c.std()


def auc(s, m, w=None):
    s, yy = s[m], y[m]; ww = np.ones(len(s)) if w is None else w[m]; o = np.argsort(s, kind="stable"); yy, ww = yy[o], ww[o]
    wp = ww * yy; wn = ww * (1 - yy); cn = np.cumsum(wn) - wn; return (wp * cn).sum() / (wp.sum() * wn.sum())


def cold_mask(cut, evs, uid_of_ev):   # users with <= 2 train events before the cut
    cnt = np.bincount(e_user[e_ts < cut], minlength=int(e_user.max()) + 1); return cnt[uid_of_ev[evs]] <= 2


rng = np.random.default_rng(0); halves = []
for rep in range(2):
    p = rng.permutation(E); h = np.zeros(E, bool); h[p[: E // 2]] = True; halves += [np.repeat(h, 10), np.repeat(~h, 10)]
cold = np.repeat(cold_mask(T0 + 4 * DAY, ev[::10], e_user), 10)


def auc_rows(s, rows):
    s, yy = s[rows], y[rows]; o = np.argsort(s, kind="stable"); yy = yy[o]; ng = 1 - yy; cn = np.cumsum(ng) - ng; return (yy * cn).sum() / (yy.sum() * ng.sum())


def boot(sa, sb, m, B=200, seed=5):   # event bootstrap P(AUC(sb) - AUC(sa) > 0) over the rows m
    idx = np.flatnonzero(m[::10]); r = np.random.default_rng(seed); k = 0
    for _ in range(B):
        e = r.choice(idx, len(idx)); rows = (e[:, None] * 10 + np.arange(10)).ravel(); k += auc_rows(sb, rows) > auc_rows(sa, rows)
    return k / B


def read(c, name):
    net = lambda g, m, w=None: (auc(base + g * c, m, w) - auc(base, m, w)) * 1e6
    sel = {g: np.mean([net(g, halves[h]) for h in (0, 1)]) for g in GRID}; g = max(sel, key=sel.get)
    print(f"{name}: select {{0,1}} net by g " + " ".join(f"{k}:{v:+.1f}" for k, v in sel.items()) + f" -> g {g}", flush=True)
    r2 = np.random.default_rng(7); res = {}
    for h in (2, 3):
        m = halves[h]; cost = np.mean([(auc(base + g * c.reshape(-1, 10)[r2.permutation(E)].ravel(), m) - auc(base, m)) * 1e6 for _ in range(3)])
        res[h] = (net(g, m), net(g, m, dw), net(g, m, aw), cost, net(g, m & cold))
        bs = boot(base, base + g * c, m)
        print(f"  confirm half {h}: net {res[h][0]:+7.1f}  delay-w {res[h][1]:+7.1f}  act-w {res[h][2]:+7.1f}  shuffle cost {cost:+7.1f}  "
              f"cold-slice net {res[h][4]:+7.1f}  boot P {bs:.3f}", flush=True)
    mn = np.mean([res[h][0] for h in (2, 3)]); mc = np.mean([res[h][3] for h in (2, 3)])
    ok = all(res[h][0] > 0 and res[h][1] > 0 and res[h][2] > 0 for h in (2, 3)) and mn >= 2 * abs(mc)
    print(f"  VAL {'PASS' if ok else 'FAIL'}: confirm mean net {mn:+.1f}, cost {mc:+.1f}, leg-5 bar {2 * abs(mc):.1f}", flush=True)
    return g


NAME = os.environ["NAME"]; vr = np.load("box/work/k24/v_Rva.npy")
cva = to_pool(np.load(pinned(os.environ["VA"])).ravel(), vr)
if os.environ.get("COLDONLY") == "1":
    cva = np.where(cold, cva, np.nan); cva = np.where(np.isnan(cva), np.nanmean(cva), cva)
c = std(cva); g = read(c, NAME)
if os.environ.get("CTL_VA"):
    cc = std(to_pool(np.load(pinned(os.environ["CTL_VA"])).ravel(), vr)); read(cc, NAME + " CONTROL")
    print(f"  corr arm vs control (pool, z) {np.corrcoef(c, cc)[0, 1]:.5f}", flush=True)

if os.environ.get("D6"):   # fresh-event d6 leg at the selected g
    rows6 = np.load(pinned(Q + "d6/box5_d6_rows.npy@dec258b6")); y6 = np.load(pinned(Q + "d6/box5_d6_y.npy@1d9fc130")).astype(np.int8)
    b6 = np.load(pinned(R + ("box5_BL22_d6.npy@43ad953d" if BASE == "BL22" else "box3_RAY_d6_base.npy@eb2def67"))).astype(float); ev6 = r_ev[rows6]
    fresh = ~np.isin(ev6, ev); dr = np.load("box/work/k24/d6_Rva.npy")
    assert np.array_equal(fresh, np.load(pinned(R + "box5_d6_fresh_mask.npy@66fd0041")).astype(bool)), "fresh mask != box5's"
    def map6(col): o = np.argsort(dr); i = np.searchsorted(dr[o], rows6); assert np.array_equal(dr[o][i], rows6); return col[o][i]
    def auc6(s, m): s, yy = s[m], y6[m]; o = np.argsort(s, kind="stable"); yy = yy[o]; ng = 1 - yy; cn = np.cumsum(ng) - ng; return (yy * cn).sum() / (yy.sum() * ng.sum())
    cold6 = np.repeat(cold_mask(T0 + 6 * DAY, ev6[::10], e_user), 10)
    for tag, key in (("arm", "D6"), ("control", "CTL_D6")):
        if not os.environ.get(key):
            continue
        c6 = map6(np.load(pinned(os.environ[key])).ravel())
        if os.environ.get("COLDONLY") == "1":
            c6 = np.where(cold6, c6, np.nan); c6 = np.where(np.isnan(c6), np.nanmean(c6), c6)
        c6 = std(c6); r3 = np.random.default_rng(9); E6 = len(y6) // 10
        net6 = (auc6(b6 + g * c6, fresh) - auc6(b6, fresh)) * 1e6
        cost6 = np.mean([(auc6(b6 + g * c6.reshape(-1, 10)[r3.permutation(E6)].ravel(), fresh) - auc6(b6, fresh)) * 1e6 for _ in range(3)])
        print(f"  d6 fresh ({fresh.sum() // 10:,} events) {tag} at g {g}: net {net6:+7.1f}  cost {cost6:+7.1f}  gross {net6 - cost6:+7.1f}  "
              f"cold-slice net {(auc6(b6 + g * c6, fresh & cold6) - auc6(b6, fresh & cold6)) * 1e6:+7.1f}", flush=True)
