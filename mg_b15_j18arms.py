#!/usr/bin/env python3
"""loop-magpie B15 + B16 (docs/LOOP_magpie/QUEUE.md B15/B16, AUDIT.md F2/F3/F5/F6/F9): head arms on box2's J18 frame.

J18 (box2_j18n6, val 0.81678, in the combo as box2_j18n6x) = ONE LightGBM on 318 columns (every K24 production cache
column via XCOLS='.', the L1 + L14 b0 per-day lineage columns LIN=l1l14, the Q11/Q23 expo block, L28 expoB + G5) trained
by mg_head.lgb_bag with the L15-head defaults (63 leaves, min_data 300, ff 0.8, l2 1, lr 0.03, NO init_score), NR=600
picked on a 300-step grid on the reported val rows, 4 seeds. This script re-runs J18's head on J18's own frame and adds
the arms the audit asks for. The frame is J18's EXACTLY: mg_head.py (the d874297 copy in J18's worktree, unedited) is
exec'd up to its dispatch line and its run_head() builds the frame; its lgb_bag is swapped for a capture, so no row,
column or label differs from J18. Nothing new is read (leak status = J18's).

  python mg_b15_j18arms.py selftest            # synthetic checks (weighted AUC, nested n*, stitching); no data
  python mg_b15_j18arms.py b15                 # val: control + config-pair / init arms, 3 readings each -> W/b15.json
  python mg_b15_j18arms.py b16                 # val: twin-column prune x ff 0.5/0.8 on the B15 best config -> W/b16.json
  python mg_b15_j18arms.py pick                # best arm over B15 + B16 vs control -> W/best.json (VERDICT lines)
  python mg_b15_j18arms.py gate                # run FROM $BOX: house refit of the best arm vs pool + kept, REPLACING J18
  python mg_b15_j18arms.py final               # final mode, the picked arm at n*(full val) x GROW -> W/l1/NAMEx_ev.npy

Members (LightGBM, binary, bagging 0.8/1; num_threads NT):
  j18 = 63 leaves / min_data 300 / ff 0.8 / l2 1 / lr 0.03 (mg_head.lgb_bag exactly, seeds 0..3)
  c0  = 31 / 1000 / 0.4 / l2 10 / lr 0.03, c1 = 63 / 500 / 0.5 / l2 10 / lr 0.02 (box/family.py:34-35 BAG_CFGS; seeds
        CSEEDS, default 1,2 as family.py); suffix i = init_score logit(postU_pclick) (family.py:166/211; the column is in
        J18's row via XCOLS='.'), train and test.
B15 arms: control4 (j18 x 4 seeds = J18 as shipped; STOP unless AUC at 600 rounds is within TOL 1e-4 of J18_REF),
  control (j18 seeds 0,1 = the NSEED 2 reference every delta is paired against), c0, c1, c0i, c1i, pair (c0 + c1),
  pairi (c0i + c1i = config pair + backbone init). Each member is trained once to NMAX rounds; raw scores are kept on a
  CH-round grid, so every arm gets three readings from the same trees:
    fixed  = J18's round rule: 600 rounds;
    full   = family.py's rule: per config, n* = argmax of the mean per-seed AUC on the FULL val (optimistic);
    nested = per config, n* chosen on event half A and applied to half B, and vice versa (halves = hash of the event id,
             never the reported half); the two halves are stitched into one val vector (rank scale, comparable).
  Arm score = mean over members of rankdata(raw at the member's n*) / n (mg_head's rank average). Deltas: arm(nested) -
  control(nested) on the full val, per hash fold (4), and a paired event bootstrap (NB 200 draws: SE, 95 % CI).
  B15 verdict on the best candidate arm: PASS >= +0.0005 and CI low > 0; PARK +0.0002..+0.0005; DEAD < +0.0002.
B16 arms: on the best B15 arm (control included), drop (a) `_rk$`, (b) (a) + `_(evmax|evmean)$`, (c) (b) + `exd[0-9]+`,
  each at feature_fraction 0.5 and 0.8 for every member, same seeds, init and nested n*. Lineage columns (not in the
  cache / expo blocks) are left alone unless PRUNE_LIN=1 (AUDIT counts: 27 / +14 / +16). B16 verdict vs the B15 best:
  PASS >= +0.0005, PARK within +-0.0002, DEAD < -0.0002.
pick: the best arm over all B15 candidates and B16 arms by nested AUC; SINGLE PASS = >= +0.0005 over control with CI low
  > 0 (B15 bar); GATE_READ = >= +0.0002 (gate for the record). gate (cwd $BOX; box/gate.py imported as box2_combo.py
  does): base = r6_rg pool + $KEPT minus every kept name matching SIB (default j18); incumbent = J18's val file (J18VA,
  J18RVA). House refit (Caruana 48, gate.py halves: default_rng(0), 2 reps x 2 event halves): replacement = (base + arm)
  - (base + J18) [PASS >= +0.00010 with 4/4 > 0], addition = (base + J18 + arm) - (base + J18), no-J18 = (base + arm) -
  base, incumbent = (base + J18) - base. Nothing is kept or logged in box/gate_log.tsv; Luka keeps.
final: the picked arm in final mode (J18's final frame: column files day 1-7, expo/expoB final), each member at
  round(n*_full x GROW) rounds (GROW 1.42, as family.py and J18's 850 = 600 x 1.42); writes W/l1/<NAME>x_ev.npy,
  W/<NAME>_Rev.npy (final_Rev order) and W/<NAME>x_va.npy + W/<NAME>_Rva.npy (the nested val vector) for gate.py keep.

Env: W (box/work/b15), CACHE ($BOX/box/work/k24), XF (expoBg5 = J18 as shipped; expoBg6 -> J18_REF 0.81687), J18_REF
(0.81678), TOL (1e-4), NT (48), NMAX (1200), CH (50), CSEEDS (1,2), NB (200), GROW (1.42), PRUNE_LIN (0), ARMS16
(rk,rkev,rkevx), FFS16 (0.5,0.8), SMOKE (1: 10 % of the training events, NMAX 100, 1 cfg seed, no STOP check, W suffixed
_smoke), J18VA / J18RVA (J18's shipped val file and its rows), KEPT (box/kept.json), SIB (j18), GJOBS (16), GSTEPS (48),
GATE_BAR (1e-4), NAME (box2_j18b15), ARM (override the picked arm for gate / final).
Leak: identical rows, columns and labels to J18 (asserted through mg_head's own asserts; F9 assert: no
`^(pool_cos|cooc_cos)_all` column); n* never chosen on the rows it is reported on (nested); eval labels never read.
"""
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
F32 = np.float32
STEP = sys.argv[1] if len(sys.argv) > 1 else ""
assert STEP in ("selftest", "b15", "b16", "pick", "gate", "final"), f"unknown step {STEP!r}"

SMOKE = int(os.environ.get("SMOKE", 0))
W = os.environ.get("W", "box/work/b15") + ("_smoke" if SMOKE else "")
NT = int(os.environ.get("NT", 48))
NMAX = int(os.environ.get("NMAX", 100 if SMOKE else 1200)); CH = int(os.environ.get("CH", 50))
assert NMAX % CH == 0, "NMAX must be a multiple of CH"
GRID = np.arange(CH, NMAX + 1, CH)
CSEEDS = [int(s) for s in os.environ.get("CSEEDS", "1" if SMOKE else "1,2").split(",")]
NB = int(os.environ.get("NB", 20 if SMOKE else 200)); GROW = float(os.environ.get("GROW", 1.42))
XF = os.environ.get("XF", "expoBg5")
J18_REF = float(os.environ.get("J18_REF", 0.81687 if XF == "expoBg6" else 0.81678)); TOL = float(os.environ.get("TOL", 1e-4))
FIXED_NR = 600                                    # J18's val round rule
PASS1, PARK1 = 5e-4, 2e-4

BASE_PRM = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, verbose=-1)
CFGS = {"j18": dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.8, lambda_l2=1.0),
        "c0": dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, lambda_l2=10.0),
        "c1": dict(learning_rate=0.02, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, lambda_l2=10.0)}
PRUNES = {"rk": r"_rk$", "rkev": r"(_rk$|_(evmax|evmean)$)", "rkevx": r"(_rk$|_(evmax|evmean)$|exd[0-9]+)"}


# ====================================================================== small numerics
def rk(v):
    from scipy.stats import rankdata
    return (rankdata(v) / len(v)).astype(F32)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def wprep(s):
    o = np.argsort(s, kind="mergesort"); ss = s[o]
    grp = np.r_[0, np.cumsum(ss[1:] != ss[:-1])]
    return o, grp, int(grp[-1]) + 1


def wauc(prep, y, w):
    """AUC with row weights (ties = 1/2), O(n) given the sort in prep."""
    o, grp, G = prep; yo = y[o].astype(np.float64); wo = w[o]
    wp = np.bincount(grp, wo * yo, G); wn = np.bincount(grp, wo * (1 - yo), G)
    cn = np.cumsum(wn) - wn
    return float((wp * (cn + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def paired(a, b, y, ev_idx, fold4, nb, seed=0):
    """a - b: full-val AUC delta, per hash fold, paired event bootstrap (mean, SE, 2.5 / 97.5 %)."""
    d = auc(y, a) - auc(y, b)
    df = [auc(y[fold4 == f], a[fold4 == f]) - auc(y[fold4 == f], b[fold4 == f]) for f in range(4)]
    pa, pb = wprep(a), wprep(b); rng = np.random.default_rng(seed); nev = int(ev_idx.max()) + 1; bs = []
    for _ in range(nb):
        w = np.bincount(rng.integers(0, nev, nev), minlength=nev).astype(np.float64)[ev_idx]
        bs.append(wauc(pa, y, w) - wauc(pb, y, w))
    bs = np.array(bs)
    return dict(d=d, folds=[round(x, 6) for x in df], kpos=int(sum(x > 0 for x in df)), se=float(bs.std(ddof=1)),
                lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))


def fmt(p):
    return (f"{p['d']:+.5f} folds {[f'{x:+.5f}' for x in p['folds']]} ({p['kpos']}/4 > 0) "
            f"boot SE {p['se']:.5f} CI [{p['lo']:+.5f}, {p['hi']:+.5f}]")


# ====================================================================== members, arms, readings
def mkey(m):
    return (f"{m['cfg']}{'i' if m['init'] else ''}_s{m['seed']}" + (f"_ff{m['ff']:g}" if m.get("ff") else "")
            + (f"_d{m['drop']}" if m.get("drop") else ""))


def gkey(m):
    return mkey(dict(m, seed="*"))


def members(cfgs, init, seeds, ff=None, drop=""):
    return [dict(cfg=c, init=init, seed=s, ff=ff, drop=drop) for c in cfgs for s in seeds]


def b15_arms():
    A = {"control4": members(["j18"], False, [0, 1, 2, 3]), "control": members(["j18"], False, [0, 1])}
    if SMOKE:
        A["control4"] = A["control"]
    for c in ("c0", "c1"):
        A[c] = members([c], False, CSEEDS); A[c + "i"] = members([c], True, CSEEDS)
    A["pair"] = members(["c0", "c1"], False, CSEEDS); A["pairi"] = members(["c0", "c1"], True, CSEEDS)
    return A


class Frame:
    """J18's frame, built by mg_head.run_head itself (exec of mg_head.py up to its dispatch; lgb_bag captured)."""

    def __init__(self, hmode):
        class _Cap(Exception):
            pass
        os.environ.update(STEP="head", HMODE=hmode, MNL="0", LIN=os.environ.get("LIN", "l1l14"),
                          CD=os.environ.get("CD", "data_l15/l1l14"), XCOLS=os.environ.get("XCOLS", "."))
        os.environ["PRE"] = "v_" if hmode == "val" else "final_"
        cache = os.environ["CACHE"]
        os.environ["EXPO"] = f"{cache}/expo_{hmode}.npz"
        os.environ["EXPO_EXTRA"] = f"box/work/l15/{XF}_{hmode}.npz"
        for k in ("SMOKE", "POOL", "XPROD", "NOEXPO", "NOLIN", "LDROP", "MG_ADAPTERS"):
            os.environ.pop(k, None)                     # mg_head's own knobs stay at J18's values
        assert os.environ["LIN"] == "l1l14" and os.environ["XCOLS"] == "." or int(os.environ.get("B15_ANYFRAME", 0)), \
            "LIN / XCOLS differ from J18 (set B15_ANYFRAME=1 to allow)"
        path = os.environ.get("MG_HEAD", os.path.join(os.getcwd(), "mg_head.py"))
        src = open(path).read(); cut = src.index('\nif STEP == "cols":\n')
        import hashlib
        log(f"frame {hmode}: exec {path} (sha1 {hashlib.sha1(src.encode()).hexdigest()[:12]}) CACHE {cache} "
            f"EXPO {os.environ['EXPO']} EXPO_EXTRA {os.environ['EXPO_EXTRA']} LIN l1l14 CD {os.environ['CD']} XCOLS '.'")
        ns = {"__name__": "mg_head_b15", "__file__": path}
        exec(compile(src[:cut], path, "exec"), ns)
        ns.update(NT=NT, OUT=W, NAME=f"b15_{hmode}")
        box = {}

        def cap(Xtr, ytr, Xte, FN, yte, NR):
            box.update(Xtr=Xtr, ytr=ytr, Xte=Xte, FN=list(FN), yte=yte); raise _Cap()
        ns["lgb_bag"] = cap
        try:
            ns["run_head"]()
        except _Cap:
            pass
        else:
            raise SystemExit("mg_head.run_head returned without reaching lgb_bag")
        self.Xtr, self.ytr, self.Xte, self.FN, self.yte = box["Xtr"], box["ytr"], box["Xte"], box["FN"], box["yte"]
        self.expo_names = set(ns["EXPO_NAMES"])          # cache columns (XCOLS '.') + expo / extra blocks
        self.hmode = hmode
        D = os.environ.get("DATA_DIR", "data")
        if hmode == "val":
            self.Rte = np.load(f"{cache}/v_Rva.npy").astype(np.int64)
            ev = np.load(f"{D}/train.npz")["r_ev"][self.Rte].astype(np.int64)
        else:
            self.Rte = np.load(f"{cache}/final_Rev.npy").astype(np.int64)
            ev = np.load(f"{D}/eval.npz")["r_ev"][self.Rte].astype(np.int64)
        assert len(self.Rte) == len(self.Xte) and len(self.Xte) % 10 == 0
        assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "test rows are not 10-row events"
        self.ev_idx = np.arange(len(self.Xte)) // 10
        self.fold4 = ((ev * np.int64(2654435761)) % np.int64(2 ** 32)) % 4
        self.half = (self.fold4 >= 2).astype(int)          # nested n*: chosen on one half, applied to the other
        bad = [n for n in self.FN if re.search(r"^(pool_cos|cooc_cos)_all", n)]
        assert not bad, f"F9: SLATE leak columns in the frame: {bad}"
        assert "postU_pclick" in self.FN, "postU_pclick (backbone) is not in the frame"
        cb = self.FN.index("postU_pclick")
        lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
        self.init_tr = lg(self.Xtr[:, cb].astype(np.float64)); self.init_te = lg(self.Xte[:, cb].astype(np.float64))
        if SMOKE:
            keep = np.flatnonzero((np.arange(len(self.ytr)) // 10) % 10 == 0)
            self.Xtr, self.ytr, self.init_tr = self.Xtr[keep], self.ytr[keep], self.init_tr[keep]
            log(f"SMOKE: {len(keep):,} training rows (10 % of the events)")
        lin = [n for n in self.FN if n not in self.expo_names]
        log(f"frame {hmode}: train {self.Xtr.shape}, test {self.Xte.shape}, ctr {self.ytr.mean():.4f}; {len(lin)} lineage "
            f"+ {len(self.FN) - len(lin)} cache/expo columns; init logit(postU_pclick) train mean {self.init_tr.mean():.3f}")
        self.lin = set(lin)
        self._ds = None; self._dskey = None

    def keep_cols(self, drop):
        if not drop:
            return np.arange(len(self.FN))
        rx = PRUNES[drop]; PL = int(os.environ.get("PRUNE_LIN", 0))
        hit = [j for j, n in enumerate(self.FN) if re.search(rx, n) and (PL or n not in self.lin)]
        hs = set(hit)
        return np.array([j for j in range(len(self.FN)) if j not in hs])

    def dataset(self, drop, init):
        import lightgbm as lgb
        if self._dskey is not None and self._dskey[0] == drop and (init or not self._dskey[1]):
            if init and not self._dskey[1]:
                self._ds.set_init_score(self.init_tr); self._dskey = (drop, True); log("  dataset: init_score set")
            return self._ds
        self._ds = None
        kc = self.keep_cols(drop)
        X = self.Xtr if len(kc) == len(self.FN) else np.ascontiguousarray(self.Xtr[:, kc])
        ds = lgb.Dataset(X, self.ytr, feature_name=[self.FN[j] for j in kc], free_raw_data=False,
                         init_score=self.init_tr if init else None, params={"num_threads": NT, "verbose": -1})
        ds.construct()
        self._ds, self._dskey = ds, (drop, init)
        log(f"  dataset drop={drop or '-'} init={int(init)}: {len(kc)} columns")
        return ds


def train_member(F, m, nmax, grid_out=True, nround=None):
    """Train one member; val: raw score (incl. init) on the CH grid up to nmax; final: raw at nround."""
    import lightgbm as lgb
    kc = F.keep_cols(m.get("drop", ""))
    ds = F.dataset(m.get("drop", ""), m["init"])
    prm = dict(BASE_PRM, **CFGS[m["cfg"]], num_threads=NT, seed=m["seed"])
    if m.get("ff"):
        prm["feature_fraction"] = m["ff"]
    Xte = F.Xte if len(kc) == len(F.FN) else np.ascontiguousarray(F.Xte[:, kc])
    t1 = time.time()
    if not grid_out:
        bst = lgb.train(prm, ds, nround)
        out = bst.predict(Xte, raw_score=True) + (F.init_te if m["init"] else 0.0)
        log(f"  {mkey(m)}: final {nround} rounds ({time.time() - t1:.0f}s)")
        assert np.isfinite(out).all()
        return out
    bst = lgb.train(prm, ds, nmax)
    acc = F.init_te.copy() if m["init"] else np.zeros(len(Xte)); G = np.zeros((nmax // CH, len(Xte)), F32)
    for g in range(nmax // CH):
        acc += bst.predict(Xte, raw_score=True, start_iteration=g * CH, num_iteration=CH); G[g] = acc
    assert np.isfinite(G).all()
    msg = " ".join(f"{(g + 1) * CH}: {auc(F.yte, G[g]):.5f}" for g in range(len(G)) if ((g + 1) * CH) % 300 == 0
                   or g == len(G) - 1) if F.yte is not None else ""
    log(f"  {mkey(m)}: {prm['num_leaves']} leaves md {prm['min_data_in_leaf']} ff {prm['feature_fraction']} "
        f"l2 {prm['lambda_l2']} lr {prm['learning_rate']} init {int(m['init'])} ({time.time() - t1:.0f}s) AUC at {msg}")
    g = bst.feature_importance("gain"); o = np.argsort(-g); FNk = [F.FN[j] for j in kc]
    log("    top 12 gain: " + ", ".join(f"{FNk[j]} {g[j] / (g.sum() + 1e-12):.3f}" for j in o[:12]))
    return G


class Bank:
    """Member grids on disk (resumable) and in memory as within-val ranks; per-member AUC tables."""

    def __init__(self, F, nmax):
        self.F, self.nmax, self.R, self.A = F, nmax, {}, {}
        os.makedirs(W, exist_ok=True)

    def get(self, m):
        k = mkey(m)
        if k in self.R:
            return
        p, pj = f"{W}/grid_{k}.npy", f"{W}/grid_{k}.json"
        tag = dict(nmax=self.nmax, ch=CH, n=len(self.F.Xte), nfn=len(self.F.FN), xf=XF, smoke=SMOKE)
        if os.path.exists(p) and os.path.exists(pj) and json.load(open(pj)) == tag:
            G = np.load(p); log(f"  {k}: grid from {p}")
        else:
            G = train_member(self.F, m, self.nmax)
            np.save(p + ".tmp.npy", G); os.replace(p + ".tmp.npy", p); json.dump(tag, open(pj, "w"))
        y, h = self.F.yte, self.F.half
        self.A[k] = np.array([[auc(y, G[g]), auc(y[h == 0], G[g][h == 0]), auc(y[h == 1], G[g][h == 1])]
                              for g in range(len(G))])                     # [grid, full / half0 / half1]
        self.R[k] = np.stack([rk(G[g]) for g in range(len(G))])
        del G

    def prefetch(self, mems):
        """Train / load members in (drop, init) order: one Dataset per drop, init_score set once, never unset."""
        seen = {}
        for m in mems:
            seen.setdefault(mkey(m), m)
        for m in sorted(seen.values(), key=lambda m: (m.get("drop") or "", bool(m["init"]), m["cfg"], m["seed"])):
            self.get(m)

    def reading(self, mems, rule):
        """(score vector, {group: n* info}) for the rank bag of mems under rule fixed / full / nested."""
        for m in mems:
            self.get(m)
        groups = {}
        for m in mems:
            groups.setdefault(gkey(m), []).append(mkey(m))
        ng = self.nmax // CH
        n = len(self.F.Xte); s = np.zeros(n)
        info = {}
        if rule in ("fixed", "full"):
            for gk, ks in groups.items():
                if rule == "fixed":
                    gi = min(FIXED_NR, self.nmax) // CH - 1
                else:
                    gi = int(np.argmax(np.mean([self.A[k][:, 0] for k in ks], 0)))
                info[gk] = int((gi + 1) * CH)
                for k in ks:
                    s += self.R[k][gi]
            return s / len(mems), info
        for h in (0, 1):                                    # n* from the OTHER half, applied to half h
            rows = self.F.half == h
            for gk, ks in groups.items():
                gi = int(np.argmax(np.mean([self.A[k][:, 2 - h] for k in ks], 0)))   # col 1 = half0, col 2 = half1
                info.setdefault(gk, {})[f"h{h}"] = int((gi + 1) * CH)
                if gi == ng - 1:
                    log(f"  WARN {gk}: nested n* at the grid edge NMAX {self.nmax} (raise NMAX)")
                for k in ks:
                    s[rows] += self.R[k][gi][rows]
        return s / len(mems), info


def report_arms(B, arms, ref_name, ref_score, rules=("fixed", "full", "nested")):
    F = B.F; y = F.yte; out = {}; within = _ns_within()
    for name, mems in arms.items():
        rd = {}
        for rule in rules:
            s, info = B.reading(mems, rule)
            rd[rule] = dict(auc=auc(y, s), within=within(s, y), nstar=info)
            if rule == "nested":
                np.save(f"{W}/{name}_va.npy", s.astype(np.float64))
                rd[rule]["vs_ref"] = paired(s, ref_score, y, F.ev_idx, F.fold4, NB) if ref_score is not None else None
        out[name] = dict(members=mems, readings=rd)
        nn = rd["nested"]
        log(f"ARM {name:22s} fixed600 {rd['fixed']['auc']:.5f} | full {rd['full']['auc']:.5f} n* {rd['full']['nstar']} | "
            f"nested {nn['auc']:.5f} within {nn['within']:.4f} n* {nn['nstar']}"
            + (f" | vs {ref_name} {fmt(nn['vs_ref'])}" if nn.get("vs_ref") else ""))
    np.save(f"{W}/Rva.npy", F.Rte)
    return out


def _ns_within():
    def within_auc(s, yy):
        S = s.reshape(-1, 10); Y = yy.reshape(-1, 10); has = Y.sum(1) == 1
        S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
        return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)
    return within_auc                                       # = mg_head.within_auc


def verdict15(p):
    if p["d"] >= PASS1 and p["lo"] > 0:
        return "PASS"
    return "PARK" if p["d"] >= PARK1 else "DEAD"


# ====================================================================== steps
def step_b15():
    F = Frame("val"); B = Bank(F, NMAX); A = b15_arms(); y = F.yte
    # 1. control4 = J18 as shipped: reproduce before anything else is trained
    s4, _ = B.reading(A["control4"], "fixed")
    a4 = auc(y, s4)
    log(f"CONTROL J18 as shipped ({len(A['control4'])} seeds x {FIXED_NR} rounds, {XF}): val AUC {a4:.5f} "
        f"(J18_REF {J18_REF:.5f}, diff {a4 - J18_REF:+.5f}, TOL {TOL})")
    va = os.environ.get("J18VA", "")
    if va and os.path.exists(va):
        v = np.load(va).ravel(); r = np.load(os.environ["J18RVA"]).ravel().astype(np.int64)
        assert len(v) == len(r)
        o = np.argsort(r); p = np.searchsorted(r[o], F.Rte); p = np.minimum(p, len(r) - 1)
        if (r[o][p] == F.Rte).all() and not SMOKE:
            vv = v[o[p]]
            log(f"  shipped J18 val file {va}: AUC {auc(y, vv):.5f}, Pearson of ranks vs this control "
                f"{np.corrcoef(rk(vv), rk(s4))[0, 1]:.6f}")
    if not SMOKE and abs(a4 - J18_REF) > TOL:
        open(f"{W}/STOP", "w").write(f"control {a4:.5f} vs J18_REF {J18_REF:.5f}\n")
        log(f"STOP B15: the control does not reproduce J18 ({a4:.5f} vs {J18_REF:.5f} > TOL {TOL}); nothing else is run")
        sys.exit(3)
    if SMOKE:
        log("SMOKE: reproduction check skipped (10 % training rows)")
    # 2. the NSEED 2 reference and the arms (members trained once each, no-init before init)
    B.prefetch([m for v in A.values() for m in v])
    sc, _ = B.reading(A["control"], "nested")
    out = report_arms(B, {k: v for k, v in A.items()}, "control", sc)
    cands = ["c0", "c1", "c0i", "c1i", "pair", "pairi"]
    best = max(cands, key=lambda k: out[k]["readings"]["nested"]["auc"])
    pb = out[best]["readings"]["nested"]["vs_ref"]
    v15 = verdict15(pb)
    best_all = max(["control"] + cands, key=lambda k: out[k]["readings"]["nested"]["auc"])
    log(f"VERDICT B15: {v15} best arm {best} nested {out[best]['readings']['nested']['auc']:.5f} vs control {fmt(pb)} "
        f"(PASS >= +{PASS1} and CI low > 0; PARK >= +{PARK1}); B16 base = {best_all}")
    log(f"  readings for the record: control4 fixed600 {a4:.5f}; pairi (config pair + init) nested "
        f"{out['pairi']['readings']['nested']['auc']:.5f}; pair nested {out['pair']['readings']['nested']['auc']:.5f}")
    json.dump(dict(arms=out, control4_fixed600=a4, j18_ref=J18_REF, best=best, verdict=v15, b16_base=best_all,
                   xf=XF, nmax=NMAX, ch=CH, smoke=SMOKE), open(f"{W}/b15.json", "w"), indent=1, default=float)


def step_b16():
    J = json.load(open(f"{W}/b15.json")); base = J["b16_base"]; bm = J["arms"][base]["members"]
    F = Frame("val")
    ns_full = J["arms"][base]["readings"]["full"]["nstar"]
    nmax16 = min(NMAX, max(300 if not SMOKE else CH, int(math.ceil(1.5 * max(ns_full.values()) / CH)) * CH))
    B = Bank(F, nmax16)
    ref = np.load(f"{W}/{base}_va.npy"); ctl = np.load(f"{W}/control_va.npy"); y = F.yte
    arms = {}
    for tag in [t for t in os.environ.get("ARMS16", "rk,rkev,rkevx").split(",") if t]:
        kc = set(F.keep_cols(tag).tolist()); dropped = [F.FN[j] for j in range(len(F.FN)) if j not in kc]
        log(f"B16 prune {tag} ({PRUNES[tag]!r}): {len(dropped)} columns dropped, {len(kc)} kept: {dropped[:40]}"
            + (" ..." if len(dropped) > 40 else ""))
        if not dropped:
            log(f"  WARN prune {tag}: nothing matched; arm skipped"); continue
        for ff in [float(x) for x in os.environ.get("FFS16", "0.5,0.8").split(",")]:
            arms[f"{base}_{tag}_ff{ff:g}"] = [dict(m, ff=ff, drop=tag) for m in bm]
    log(f"B16 on base arm {base} (nested {J['arms'][base]['readings']['nested']['auc']:.5f}), NMAX {nmax16}, "
        f"arms {list(arms)}")
    B.prefetch([m for v in arms.values() for m in v])
    out = report_arms(B, arms, base, ref)
    res = {}
    for k, v in out.items():
        p = v["readings"]["nested"]["vs_ref"]
        vd = "PASS" if p["d"] >= PASS1 else ("PARK" if abs(p["d"]) <= PARK1 else ("DEAD" if p["d"] < -PARK1 else "SUBBAR"))
        pc = paired(np.load(f"{W}/{k}_va.npy"), ctl, y, F.ev_idx, F.fold4, NB)
        v["readings"]["nested"]["vs_control"] = pc
        res[k] = vd
        log(f"VERDICT B16 {k}: {vd} vs {base} {fmt(p)} | vs control {pc['d']:+.5f}")
    json.dump(dict(arms=out, base=base, verdicts=res, nmax=nmax16, smoke=SMOKE), open(f"{W}/b16.json", "w"), indent=1,
              default=float)


def step_pick():
    J15 = json.load(open(f"{W}/b15.json")); cand = {}
    for k in ("c0", "c1", "c0i", "c1i", "pair", "pairi"):
        cand[k] = (J15["arms"][k], "b15")
    if os.path.exists(f"{W}/b16.json"):
        for k, v in json.load(open(f"{W}/b16.json"))["arms"].items():
            cand[k] = (v, "b16")
    else:
        log("pick: no b16.json (B16 not run); B15 arms only")
    best = os.environ.get("ARM") or max(cand, key=lambda k: cand[k][0]["readings"]["nested"]["auc"])
    a, src = cand[best]; rd = a["readings"]["nested"]
    p = rd.get("vs_control") or rd["vs_ref"]                   # b15 arms: vs_ref IS vs control
    single = "PASS" if (p["d"] >= PASS1 and p["lo"] > 0) else ("GATE_READ" if p["d"] >= PARK1 else "DEAD")
    out = dict(arm=best, src=src, members=a["members"], nstar_full=a["readings"]["full"]["nstar"], nested_auc=rd["auc"],
               vs_control=p, single=single, va=os.path.abspath(f"{W}/{best}_va.npy"), rva=os.path.abspath(f"{W}/Rva.npy"))
    json.dump(out, open(f"{W}/best.json", "w"), indent=1, default=float)
    log(f"VERDICT PICK: {single} best arm {best} ({src}) nested {rd['auc']:.5f}, vs control (NSEED 2, nested) {fmt(p)}; "
        f"control4 as shipped {J15['control4_fixed600']:.5f}; n*(full) {out['nstar_full']}")


_GX, _HALVES, _Y = {}, [], None


def _car(t):
    from sklearn.metrics import roc_auc_score
    name, hi = t; X = _GX[name]; tr = _HALVES[hi]; te = ~tr; yy = _Y[tr]; Xt = X[tr]
    steps = int(os.environ.get("GSTEPS", 8 if SMOKE else 48))
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(Xt))
    for s in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * s + Xt[:, j]) / (s + 1)))
        cnt[j] += 1; cur = (cur * s + Xt[:, j]) / (s + 1)
    return name, hi, float(roc_auc_score(_Y[te], X[te] @ cnt)), cnt[-1]


def step_gate():
    import importlib.util
    import multiprocessing as mp
    global _Y
    bj = json.load(open(os.environ.get("BEST", f"{W}/best.json")))
    sys.argv = ["gate.py", "show"]
    spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    sib = os.environ.get("SIB", "j18"); kp = os.environ.get("KEPT", "box/kept.json")
    allk = json.load(open(kp)); G.kept = [k for k in allk if not re.search(sib, k["name"])]
    log(f"gate: kept {kp}: {[k['name'] for k in allk]}; left out (SIB {sib!r}): "
        f"{[k['name'] for k in allk if re.search(sib, k['name'])]}")
    S = G.pool("va"); base_cols = [s for s, _ in S.values()]; _Y = G.y
    inc = G.load_va(os.environ["J18VA"], os.environ["J18RVA"]); cand = G.load_va(bj["va"], bj["rva"])
    blend = G.blend(S)
    log(f"gate: base = pool + kept\\SIB ({len(base_cols)} cols) val {auc(_Y, blend):.5f}; incumbent J18 alone "
        f"{auc(_Y, inc):.5f}; arm {bj['arm']} alone {auc(_Y, cand):.5f}; within Spearman arm vs base "
        f"{G.within_spearman(cand, blend):.3f}, vs J18 {G.within_spearman(cand, inc):.3f}")
    _GX.update(base=np.column_stack(base_cols), inc=np.column_stack(base_cols + [inc]),
               cand=np.column_stack(base_cols + [cand]), both=np.column_stack(base_cols + [inc, cand]))
    rng = np.random.default_rng(0)
    for rep in range(2):
        half = np.repeat(rng.random(len(_Y) // 10) < 0.5, 10)
        _HALVES.extend([half, ~half])
    tasks = [(n, h) for n in _GX for h in range(4)]
    with mp.get_context("fork").Pool(min(int(os.environ.get("GJOBS", 16)), len(tasks))) as pool:
        R = pool.map(_car, tasks)
    sc = {(n, h): (a, w) for n, h, a, w in R}
    d = lambda a, b: np.array([sc[a, h][0] - sc[b, h][0] for h in range(4)])
    rd = {"replacement (base+arm) - (base+J18)": d("cand", "inc"), "addition (base+J18+arm) - (base+J18)": d("both", "inc"),
          "no-J18 (base+arm) - base": d("cand", "base"), "incumbent (base+J18) - base": d("inc", "base")}
    for k, v in rd.items():
        log(f"  house {k}: {v.mean():+.5f} folds {np.round(v, 5)} ({int((v > 0).sum())}/4 > 0)")
    log(f"  arm weight in cand refit {np.mean([sc['cand', h][1] for h in range(4)]):.1f}/48, in both "
        f"{np.mean([sc['both', h][1] for h in range(4)]):.1f}/48")
    r = rd["replacement (base+arm) - (base+J18)"]; bar = float(os.environ.get("GATE_BAR", 1e-4))
    ok = r.mean() >= bar and (r > 0).all()
    verdict = "PASS" if ok else "FAIL"
    log(f"GATE B15 {bj['arm']}: {verdict} replacement {r.mean():+.5f} ({int((r > 0).sum())}/4) bar +{bar:g} 4/4")
    json.dump(dict(arm=bj["arm"], verdict=verdict, readings={k: v.tolist() for k, v in rd.items()}),
              open(os.environ.get("GATE_OUT", f"{W}/gate.json"), "w"), indent=1)


def step_final():
    bj = json.load(open(f"{W}/best.json")); name = os.environ.get("NAME", "box2_j18b15") + ("_smoke" if SMOKE else "")
    F = Frame("final")
    mems = sorted(bj["members"], key=lambda m: (m.get("drop") or "", m["init"]))
    preds = []
    for m in mems:
        n = 20 if SMOKE else int(round(bj["nstar_full"][gkey(m)] * GROW))
        preds.append(rk(train_member(F, m, None, grid_out=False, nround=n)))
    ev = np.mean(preds, 0).astype(np.float64)
    assert len(ev) == 529390 and np.isfinite(ev).all()
    os.makedirs(f"{W}/l1", exist_ok=True)
    np.save(f"{W}/l1/{name}x_ev.npy", ev); np.save(f"{W}/{name}_Rev.npy", F.Rte)
    np.save(f"{W}/{name}x_va.npy", np.load(bj["va"])); np.save(f"{W}/{name}_Rva.npy", np.load(bj["rva"]))
    log(f"wrote {W}/l1/{name}x_ev.npy + {W}/{name}_Rev.npy (final_Rev order) and {W}/{name}x_va.npy + {name}_Rva.npy; "
        f"arm {bj['arm']} n*(full) {bj['nstar_full']} x {GROW}")
    if not SMOKE:
        open(f"{W}/{name}_FINAL_DONE", "w").close()


def step_selftest():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    n = 20000; y = (rng.random(n) < 0.1).astype(np.int8); s = np.round(rng.normal(size=n) + y, 1)
    w = rng.integers(0, 3, n).astype(np.float64)
    assert abs(wauc(wprep(s), y, np.ones(n)) - roc_auc_score(y, s)) < 1e-12
    assert abs(wauc(wprep(s), y, w) - roc_auc_score(y, s, sample_weight=w)) < 1e-9
    p = paired(s + 0.3 * y, s, y, np.arange(n) // 10, (np.arange(n) // 10) % 4, 30)
    assert p["d"] > 0 and p["lo"] > 0 and p["kpos"] == 4, p
    assert mkey(dict(cfg="c0", init=True, seed=2, ff=0.5, drop="rk")) == "c0i_s2_ff0.5_drk"
    assert gkey(dict(cfg="c0", init=True, seed=2, ff=None, drop="")) == "c0i_s*"
    for tag, rx in PRUNES.items():
        names = ["a_rk", "a_dmax", "b_evmax", "b_evlse", "b_evmean", "xp_exd12", "xp_ex_cos_rk", "rk_x"]
        hit = [x for x in names if re.search(rx, x)]
        want = {"rk": ["a_rk", "xp_ex_cos_rk"], "rkev": ["a_rk", "b_evmax", "b_evmean", "xp_ex_cos_rk"],
                "rkevx": ["a_rk", "b_evmax", "b_evmean", "xp_exd12", "xp_ex_cos_rk"]}[tag]
        assert hit == want, (tag, hit)

    class FakeF:                                             # nested n*: a member whose half-1 peak is late
        pass
    F = FakeF(); F.Xte = np.zeros(20); F.yte = np.r_[np.zeros(10), np.ones(10)].astype(np.int8)
    F.half = np.r_[np.zeros(5), np.ones(5), np.zeros(5), np.ones(5)].astype(int)
    B = Bank.__new__(Bank); B.F, B.nmax, B.R, B.A = F, 3 * CH, {}, {}
    m = dict(cfg="j18", init=False, seed=0)
    B.A[mkey(m)] = np.array([[0.5, 0.9, 0.1], [0.6, 0.5, 0.5], [0.7, 0.1, 0.9]])
    B.R[mkey(m)] = np.stack([np.full(20, g, F32) for g in range(3)])
    s, info = B.reading([m], "nested")
    assert info["j18_s*"] == {"h0": 3 * CH, "h1": CH} and (s[F.half == 0] == 2).all() and (s[F.half == 1] == 0).all(), info
    s, info = B.reading([m], "full"); assert info["j18_s*"] == 3 * CH
    print("SELFTEST_OK", flush=True)


{"selftest": step_selftest, "b15": step_b15, "b16": step_b16, "pick": step_pick, "gate": step_gate,
 "final": step_final}[STEP]()
