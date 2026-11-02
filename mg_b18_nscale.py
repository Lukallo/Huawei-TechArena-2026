#!/usr/bin/env python3
"""loop-magpie B18 (docs/LOOP_magpie/QUEUE.md B18, AUDIT.md F8): validate the 3-frame -> 6-frame jump of the production
exposure family (box/family.py, tsfx24g recipe on the K24 caches). Production picks n* on VAL_DAY=4 (3 training frames,
days 1-3) and ships finals trained on 6 frames at n* x 1.42 (GROW, family.py). Here the same family is trained on a
VAL_DAY=6 split (5 frames, days 1-5; targets = first events on day 6, eval-like) and scored at round(n*_4 x m) for
m in B18_MULTS, plus the day-6 oracle n*_5 and the "1.42 at 6 frames" equivalent multiplier for 5 frames.

box/family.py is NOT edited: `fam` execs its source with three textual hooks:
  (1) c_te = T0 + B18_VD * DAY (family.py hardcodes day 4 in val mode),
  (2) exposure cache DIR/expo_val_d<VD>.npz when VD != 4 (never mixes with the day-4 cache),
  (3) an assert that the cache IS a VAL_DAY=B18_VD split (VD - 1 training blocks, all training targets < c_te,
      all val targets >= c_te) before any feature is built.

  python mg_b18_nscale.py chk          # env DIR6 PRE VD: split structure + leak asserts on the cache -> CHK_OK
  python mg_b18_nscale.py nmax         # env NSTAR4 MULTS: prints the grid cap for the day-VD runs
  MODE=val DIR=.. PRE=.. NAME=.. B18_VD=6 [B18_NSTAR4=<json> B18_MULTS=.. B18_REFDIR=<day-4 DIR>] python mg_b18_nscale.py fam
                                       # = box/family.py on that split; with B18_NSTAR4 also the multiplier table
                                       #   -> DIR/mg_b18_<NAME>_mults.json
  B18_COMPILE_ONLY=1 python mg_b18_nscale.py fam   # patched source compiles -> PATCH_OK
  DIR=.. W6=.. REF=.. D6MAIN=.. ARMS=".." python mg_b18_nscale.py report    # order table + multiplier table + verdict
"""
import json
import math
import os
import sys
import time

import numpy as np

DAY, T0 = 86400, 1737331200
_t0 = time.time()


def log(*x):
    print(f"[{time.time() - _t0:6.0f}s]", *x, flush=True)


FAM = "box/family.py"
_VD = "int(os.environ.get('B18_VD', '4'))"
PATCHES = [
    ('cols = open(f"{DIR}/{PRE}cols.txt").read().split(); c_te = T0 + 4 * DAY',
     'cols = open(f"{DIR}/{PRE}cols.txt").read().split(); c_te = T0 + ' + _VD + ' * DAY'),
    ('XC = f"{DIR}/expo_{MODE}.npz"',
     'XC = f"{DIR}/expo_{MODE}" + ("" if MODE != "val" or ' + _VD + ' == 4 else f"_d{' + _VD + '}") + ".npz"'),
    ('def core(c, tgt_u, tgt_i, first_mask, pw=0.5):',
     'assert MODE != "val" or (int(blk.max()) == ' + _VD + ' - 1 and int(ets.max()) < c_te and int(te_ts.min()) >= c_te'
     ' and int(te_ts.max()) < T0 + 7 * DAY), "B18: the cache is not a VAL_DAY=B18_VD split"\n'
     'if MODE == "val": say(f"B18 split check OK: VAL_DAY {' + _VD + '}, {int(blk.max())} training blocks, val targets day {' + _VD + '}")\n\n\n'
     'def core(c, tgt_u, tgt_i, first_mask, pw=0.5):'),
]


def patched_code():
    src = open(FAM).read()
    for o, n in PATCHES:
        k = src.count(o)
        assert k == 1, f"patch anchor found {k} times in {FAM}: {o[:60]}"
        src = src.replace(o, n)
    return compile(src, os.path.abspath(FAM), "exec")


def fold_of(rows, r_ev):
    ev = r_ev[rows].astype(np.int64)
    return (ev * np.int64(2654435761) % 2**32) % 4                   # box/gate.py event folds


def parse_mults():
    return [float(x) for x in os.environ.get("B18_MULTS", "1.0,1.2,1.3,1.42,1.6").split(",") if x]


def cmd_chk():
    d, pre, vd = os.environ["DIR6"], os.environ.get("PRE", "v6_"), int(os.environ.get("VD", 6))
    T = np.load("data/train.npz")
    r_ts = T["e_ts"][T["r_ev"]]
    Rtr = np.load(f"{d}/{pre}Rtr.npy"); Rva = np.load(f"{d}/{pre}Rva.npy"); yva = np.load(f"{d}/{pre}yva.npy")
    ets, vts, c = r_ts[Rtr], r_ts[Rva], T0 + vd * DAY
    nblk = 1 + int((np.diff(ets) < 0).sum())
    log(f"{d}/{pre}: train rows {len(Rtr):,} in {nblk} blocks, ts {ets.min()}..{ets.max()}; val rows {len(Rva):,} "
        f"({len(Rva) // 10:,} events), ctr {yva.mean():.4f}, ts {vts.min()}..{vts.max()}; cutoff {c}")
    assert len(Rva) % 10 == 0 and len(yva) == len(Rva)
    assert nblk == vd - 1, f"expected {vd - 1} training blocks (STEP_H 24), got {nblk}"
    assert ets.max() < c, "a training target lies at/after the val cutoff (leak)"
    assert vts.min() >= c and vts.max() < T0 + 7 * DAY, "val targets are not all on days [VD, 7)"
    assert len(np.intersect1d(Rtr, Rva)) == 0, "train and val rows overlap"
    print("CHK_OK")


def cmd_nmax():
    n4 = json.load(open(os.environ["NSTAR4"]))
    m = max(parse_mults() + [1.42])
    print(max(600, int(math.ceil(max(int(v) for v in n4.values()) * m / 10.0)) * 10))


def mults_table(g):
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    Z, GRID, yte, SEEDS, Rte = g["Z"], g["GRID"], g["yte"], g["SEEDS"], g["Rte"]
    STEP, NMAX, ncfg = int(GRID[0]), int(GRID[-1]), len(g["BAG_CFGS"])
    n4 = {int(k): int(v) for k, v in json.load(open(os.environ["B18_NSTAR4"])).items()}
    nst5 = {int(k): int(v) for k, v in g["ns"].items()}
    fold = fold_of(Rte, g["T"]["r_ev"])
    rows5 = len(g["Rtr"])
    ref = os.environ.get("B18_REFDIR", "")
    rows3 = len(np.load(f"{ref}/v_Rtr.npy", mmap_mode="r")) if ref else 0
    rows6 = len(np.load(f"{ref}/final_Rtr.npy", mmap_mode="r")) if ref and os.path.exists(f"{ref}/final_Rtr.npy") else 0
    mults = parse_mults()
    m_eq = None
    if rows3 and rows6 and rows5 > rows3:                            # 1.42 at 6 frames, same power law, read at 5 frames
        m_eq = round(1.42 ** (math.log(rows5 / rows3) / math.log(rows6 / rows3)), 3)
        if all(abs(m_eq - m) > 1e-3 for m in mults):
            mults = sorted(mults + [m_eq])

    def aucs(p):
        return roc_auc_score(yte, p), [roc_auc_score(yte[fold == k], p[fold == k]) for k in range(4)]

    def at(rd):
        p = sum(rankdata(Z[ci, s][rd[ci] // STEP - 1]) for ci in range(ncfg) for s in SEEDS)
        single = float(np.mean([roc_auc_score(yte, Z[ci, s][rd[ci] // STEP - 1]) for ci in range(ncfg) for s in SEEDS]))
        a, af = aucs(p / p.max())
        return a, af, single

    rows = []
    for m in mults:
        rd = {ci: int(min(max(STEP, round(n4[ci] * m / STEP) * STEP), NMAX)) for ci in range(ncfg)}
        a, af, single = at(rd)
        rows.append(dict(m=m, rounds=rd, auc=a, folds=af, single=single,
                         capped=any(n4[ci] * m > NMAX + STEP / 2 for ci in range(ncfg)), eq=(m == m_eq)))
    a, af, single = at(nst5)
    oracle = dict(m="oracle", rounds=nst5, auc=a, folds=af, single=single, capped=False, eq=False)
    base = [r for r in rows if abs(r["m"] - 1.42) < 1e-9]
    assert base, "B18_MULTS must contain 1.42 (the production GROW)"
    base = base[0]
    for r in rows + [oracle]:
        r["d"] = r["auc"] - base["auc"]; r["dfold"] = [x - y for x, y in zip(r["folds"], base["folds"])]
        r["pos"] = int(sum(x > 0 for x in r["dfold"]))
    log(f"B18 multiplier table (n*_4 {n4}, n*_{len(np.unique(g['blk']))}f oracle {nst5}, grid cap {NMAX}; "
        f"rows 3f {rows3:,} / {len(np.unique(g['blk']))}f {rows5:,} / 6f {rows6:,}; m_eq(1.42@6f) {m_eq})")
    log(f"  {'mult':>8s} {'rounds':>14s} {'bag AUC':>9s} {'d vs 1.42':>10s} {'folds+':>6s} {'mean single':>11s}")
    for r in rows + [oracle]:
        mm = r["m"] if r["m"] == "oracle" else f"x{r['m']:.3g}" + ("*" if r["eq"] else "")
        log(f"  {mm:>8s} {'/'.join(str(r['rounds'][c]) for c in range(ncfg)):>14s} {r['auc']:9.5f} {r['d']:+10.5f} "
            f"{r['pos']:>4d}/4 {r['single']:11.5f}" + ("  (at grid cap)" if r["capped"] else ""))
    best = max(rows, key=lambda r: r["auc"])
    ratio = {ci: nst5[ci] / n4[ci] for ci in range(ncfg)}
    ex = {}
    if rows3 and rows5 > rows3:
        for ci in range(ncfg):
            b = math.log(ratio[ci]) / math.log(rows5 / rows3)
            ex[ci] = dict(exponent=b, grow6=(rows6 / rows3) ** b if rows6 else None)
    out = dict(n4=n4, n5=nst5, ratio=ratio, oracle_capped=any(v >= NMAX for v in nst5.values()), nmax=NMAX,
               rows3=rows3, rows5=rows5, rows6=rows6, m_eq=m_eq, rows=rows, oracle=oracle, best_m=best["m"],
               best_d=best["d"], best_pos=best["pos"], measured=ex)
    if rows3 and rows6 and rows5 > rows3:
        out["best_grow6"] = (rows6 / rows3) ** (math.log(best["m"]) / math.log(rows5 / rows3))
    for ci in range(ncfg):
        log(f"  cfg {ci}: n*_5f/n*_3f = {nst5[ci]}/{n4[ci]} = {ratio[ci]:.2f}"
            + (f" -> exponent {ex[ci]['exponent']:.2f}, implied 6-frame GROW x{ex[ci]['grow6']:.2f}" if ci in ex and ex[ci]['grow6'] else "")
            + ("  (n*_5f at grid cap: ratio is a lower bound)" if nst5[ci] >= NMAX else "")
            + ("  (n*_3f at its 600 cap: ratio is an upper bound)" if n4[ci] >= 600 else ""))
    fn = f"{g['DIR']}/mg_b18_{g['NAME']}_mults.json"
    json.dump(out, open(fn, "w"), indent=1, default=str)
    log(f"wrote {fn}")


def cmd_fam():
    code = patched_code()
    if os.environ.get("B18_COMPILE_ONLY") == "1":
        print("PATCH_OK"); return
    g = {"__name__": "__main__", "__file__": os.path.abspath(FAM)}
    try:
        exec(code, g)
    except SystemExit as e:                                          # EXPO_ONLY=1 exits 0 after caching features
        if e.code not in (0, None):
            raise
        return
    if g["MODE"] == "val" and os.environ.get("B18_NSTAR4"):
        mults_table(g)


def cmd_report():
    from sklearn.metrics import roc_auc_score
    D4, W6 = os.environ.get("DIR", "box/work/k24").rstrip("/"), os.environ["W6"].rstrip("/")
    P4, P6 = os.environ.get("PRE4", "v_"), os.environ.get("PRE6", "v6_")
    REF, D6MAIN = os.environ.get("REF", "k24g"), os.environ.get("D6MAIN", "mg_b18_k24g")
    arms = os.environ.get("ARMS", "").split()

    def yof(d, pre, R):
        Rv, yv = np.load(f"{d}/{pre}Rva.npy"), np.load(f"{d}/{pre}yva.npy")
        full = np.full(int(max(Rv.max(), R.max())) + 1, -1, np.int8); full[Rv] = yv
        y = full[R]; assert (y >= 0).all(), f"rows not in {d}/{pre}Rva.npy"
        return y

    def auc(d, pre, pf, rf):
        if not (os.path.exists(pf) and os.path.exists(rf)):
            return None
        p, R = np.load(pf), np.load(rf); assert len(p) == len(R), pf
        return roc_auc_score(yof(d, pre, R), p)

    fam = lambda d, n: (f"{d}/fam_{n}_pva_bag.npy", f"{d}/fam_{n}_Rva.npy")
    tab = [("sf_bag (pipeline BAG)", auc(D4, P4, f"{D4}/{P4}pva_bag.npy", f"{D4}/{P4}Rva.npy"),
            auc(W6, P6, f"{W6}/{P6}pva_bag.npy", f"{W6}/{P6}Rva.npy")),
           ("k24g (family, control)", auc(D4, P4, *fam(D4, REF)), auc(W6, P6, *fam(W6, D6MAIN)))]
    for a in arms:
        tab.append((a, auc(D4, P4, *fam(D4, f"mg_b18_{a}")), auc(W6, P6, *fam(W6, f"mg_b18_{a}"))))
    tab = [t for t in tab if t[1] is not None and t[2] is not None]
    print("B18 standalone order, VAL_DAY=4 (3 frames) vs VAL_DAY=6 (5 frames); own n* per day (family val rule)")
    r4 = {t[0]: i + 1 for i, t in enumerate(sorted(tab, key=lambda t: -t[1]))}
    r6 = {t[0]: i + 1 for i, t in enumerate(sorted(tab, key=lambda t: -t[2]))}
    ctl = [t for t in tab if t[0].startswith("k24g")]
    k4, k6 = (ctl[0][1], ctl[0][2]) if ctl else (0.0, 0.0)
    print(f"  {'family':26s} {'AUC d4':>8s} {'rank':>4s} {'AUC d6':>8s} {'rank':>4s} {'gap d4':>8s} {'gap d6':>8s}")
    for nm, a4, a6 in tab:
        print(f"  {nm:26s} {a4:8.5f} {r4[nm]:4d} {a6:8.5f} {r6[nm]:4d} {a4 - k4:+8.5f} {a6 - k6:+8.5f}")
    flips = []
    for i in range(len(tab)):
        for j in range(i + 1, len(tab)):
            d4, d6 = tab[i][1] - tab[j][1], tab[i][2] - tab[j][2]
            if d4 * d6 < 0:
                flips.append((tab[i][0], tab[j][0], d4, d6, abs(d6 - d4) >= 0.0005))
    for a, b, d4, d6, big in flips:
        print(f"  FLIP {a} vs {b}: {d4:+.5f} (d4) -> {d6:+.5f} (d6)" + ("  MATERIAL (>= 0.0005)" if big else ""))
    mat = [f for f in flips if f[4]]
    print(f"B18 ORDER: {'MATERIAL FLIP' if mat else ('stable (minor flips < 0.0005)' if flips else 'stable')}"
          f" over {len(tab)} families; kept families outside the K24 lineage (mg_l1b, l15_*, rg*, J18) not re-run")
    fn = f"{W6}/mg_b18_{D6MAIN}_mults.json"
    if not os.path.exists(fn):
        print(f"B18 RECOMMENDATION: n/a ({fn} missing)"); return
    o = json.load(open(fn))
    print(f"B18 multipliers on day 6 (5 frames), n*_3f {o['n4']} -> rounds = n*_3f x m; m_eq {o['m_eq']} = x1.42 at 6 frames")
    for r in o["rows"] + [o["oracle"]]:
        mm = r["m"] if r["m"] == "oracle" else f"x{float(r['m']):.3g}" + ("*" if r["eq"] else "")
        print(f"  {mm:>8s} rounds {'/'.join(str(v) for v in r['rounds'].values()):>9s} bag {r['auc']:.5f} "
              f"d {r['d']:+.5f} ({r['pos']}/4)" + ("  at cap" if r["capped"] else ""))
    print(f"  n*_5f/n*_3f {o['ratio']}; measured 6-frame GROW " +
          str({k: (round(v['grow6'], 2) if v.get('grow6') else None) for k, v in o['measured'].items()}))
    g6 = o.get("best_grow6")
    if o["best_d"] >= 0.0002 and o["best_pos"] >= 3:
        rec = (f"CHANGE GROW to x{g6 if g6 is None else round(g6, 2)} (best x{float(o['best_m']):.3g} at 5 frames beats x1.42 by {o['best_d']:+.5f}, "
               f"{o['best_pos']}/4); rebuild tsfx24g + J18 finals")
    else:
        rec = (f"KEEP x1.42 (best x{float(o['best_m']):.3g} at 5 frames: {o['best_d']:+.5f} vs x1.42, {o['best_pos']}/4; "
               f"bar +0.0002)")
    print(f"B18 RECOMMENDATION: {rec}")


if __name__ == "__main__":
    {"chk": cmd_chk, "nmax": cmd_nmax, "fam": cmd_fam, "report": cmd_report}[sys.argv[1]]()
