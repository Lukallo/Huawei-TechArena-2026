#!/usr/bin/env python3
"""loop-magpie B17 (docs/LOOP_magpie/QUEUE.md B17, AUDIT.md F4): exact 11-way slate-MNL objective with an outside
(no-click) option as a LightGBM custom objective, mixed with the binary log loss, on the production exposure family
frame (box/family.py recipe on the K24 caches: Q11 + Q23 exposure block, backbone init logit(postU_pclick), the two
BAG_CFGS x SEEDS, n* on the 10-round grid, finals n* x 1.42). box/family.py is NOT edited: `fam` execs its source with
three textual hooks (as box/box3_famx.py does): the objective / bagging of `prm`, an optional event subset, and the
objective set-up before the training loop.

Per event e (10 contiguous rows of the training Dataset), scores s_1..s_10 (= init_score + trees, the raw margin),
outside utility c_e:
  p_j = exp(s_j) / (exp(c_e) + sum_k exp(s_k)),  p_out = exp(c_e) / (...)
  L_mnl = -log p_clicked (one click), -log p_out (no click); k >= 2 clicks: -sum_j y_j log p_j (counted, never seen)
  g_mnl_j = n_e p_j - y_j, h_mnl_j = n_e p_j (1 - p_j)       (n_e = max(#clicks, 1); exact diagonal of the Hessian)
  g = m g_mnl + (1 - m) g_bin, h = max(m h_mnl + (1 - m) h_bin, 1e-6), g_bin = sigma(s) - y, h_bin = sigma (1 - sigma)
c_e: B17_OUTC=fit (default: one global constant, Newton-fitted once on the initial scores; ~0 when the init is the
calibrated backbone logit), B17_OUTC=0 (fixed 0), B17_OUTC=col:<cache column> (per-event offset = the event's row mean
of that column, e.g. col:u_noclick_util, plus nothing else).
Bagging: B17_BAG=event (default; LightGBM row bagging OFF, each boosting call draws a Bernoulli(B17_EBAG=0.8) mask per
EVENT and zeroes g and h of the dropped events; the MNL softmax is always over the full slate), row (production
LightGBM bagging 0.8 / freq 1; gradients still computed on whole events, trees see a row subset), none.

  python mg_b17_mnlobj.py selftest                     # synthetic finite-difference check of g / h (no data) -> SELFTEST_OK
  DIR=box/work/k24 python mg_b17_mnlobj.py smoke       # 3k cache events: contiguity, FD check on 5 real events, 20
                                                       # LightGBM rounds per m with the callable objective -> SMOKE_OK
  MODE=val|final DIR=... NAME=... SEEDS=1,2 N_THREADS=.. B17_M=0.7 python mg_b17_mnlobj.py fam
                                                       # = box/family.py with this objective (outputs as family.py)
  DIR=... CTL=<name> ARMS=n1:m1,n2:m2 python mg_b17_mnlobj.py cmp     # val AUC / within-AUC paired vs the control
  python mg_b17_mnlobj.py verdict <gate log>           # house refit >= +0.00010 with 4/4 -> VERDICT B17: PASS
"""
import os
import re
import sys
import time

import numpy as np

F32 = np.float32
_t0 = time.time()


def log(*x):
    print(f"[{time.time() - _t0:6.0f}s]", *x, flush=True)


# ----------------------------------------------------------------------------------------------------------- core math
def mnl_parts(S, Y, c):
    """S, Y (n, 10) float64, c (n,) -> loss per event (n,), P (n, 10), p_out (n,), n_e (n,)."""
    mx = np.maximum(S.max(1), c)
    es = np.exp(S - mx[:, None]); eo = np.exp(c - mx)
    Z = eo + es.sum(1)
    P = es / Z[:, None]; po = eo / Z
    lse = mx + np.log(Z)
    k = Y.sum(1); ne = np.maximum(k, 1.0)
    loss = -(Y * S).sum(1) - (k == 0) * c + ne * lse
    return loss, P, po, ne


def bin_parts(S, Y):
    q = 0.5 * (1.0 + np.tanh(0.5 * S))                                # stable sigmoid
    return (np.logaddexp(0.0, S) - Y * S).sum(1), q


def mixed_loss_grad_hess(S, Y, c, m):
    """Mixed objective per event: loss (n,), grad (n, 10), hess (n, 10)."""
    lm, P, _, ne = mnl_parts(S, Y, c)
    lb, q = bin_parts(S, Y)
    g = m * (ne[:, None] * P - Y) + (1.0 - m) * (q - Y)
    h = m * (ne[:, None] * P * (1.0 - P)) + (1.0 - m) * (q * (1.0 - q))
    return m * lm + (1.0 - m) * lb, g, np.maximum(h, 1e-6)


def fit_outside_const(S, Y, it=30):
    """Global c maximising the MNL likelihood at fixed scores S (1-D Newton)."""
    c = 0.0; z = (Y.sum(1) == 0)
    for _ in range(it):
        _, _, po, ne = mnl_parts(S, Y, np.full(len(S), c))
        gr = float((ne * po - z).sum()); hs = float((ne * po * (1 - po)).sum()) + 1e-9
        c -= gr / hs
        if abs(gr / hs) < 1e-9:
            break
    return c


def fd_check(S, Y, c, ms=(0.0, 0.3, 0.7, 1.0), eps=1e-5, tag=""):
    """Central finite differences of the per-event mixed loss vs the analytic g and diagonal h. Returns max rel err."""
    worst = 0.0
    for m in ms:
        _, g, h = mixed_loss_grad_hess(S, Y, c, m)
        gn = np.zeros_like(S); hn = np.zeros_like(S)
        for e in range(S.shape[0]):
            for j in range(10):
                Sp = S.copy(); Sm = S.copy(); Sp[e, j] += eps; Sm[e, j] -= eps
                lp, gp, _ = mixed_loss_grad_hess(Sp[e:e + 1], Y[e:e + 1], c[e:e + 1], m)
                lm_, gm, _ = mixed_loss_grad_hess(Sm[e:e + 1], Y[e:e + 1], c[e:e + 1], m)
                gn[e, j] = (lp[0] - lm_[0]) / (2 * eps); hn[e, j] = (gp[0, j] - gm[0, j]) / (2 * eps)
        hh = np.where(h <= 1e-6 + 1e-12, hn, h)                          # clip floor is not a derivative
        eg = np.abs(g - gn).max() / max(np.abs(gn).max(), 1e-3); eh = np.abs(hh - hn).max() / max(np.abs(hn).max(), 1e-3)
        worst = max(worst, eg, eh)
        log(f"  FD{tag} m={m:g}: grad rel err {eg:.2e}, hess-diag rel err {eh:.2e}")
    return worst


# -------------------------------------------------------------------------------------- the objective for lgb.train
class FamObjective:
    """Built inside the patched box/family.py with the TRAINING Dataset's rows (in Dataset order)."""

    def __init__(self, ytr, ev, init, Xtr=None, cols=None, rows=None, say=log):
        self.say = say
        self.m = float(os.environ.get("B17_M", "0.7")); self.bag = os.environ.get("B17_BAG", "event")
        self.frac = float(os.environ.get("B17_EBAG", "0.8")); outc = os.environ.get("B17_OUTC", "fit")
        assert 0.0 <= self.m <= 1.0 and self.bag in ("event", "row", "none")
        n = len(ytr); assert n % 10 == 0, f"B17: {n} training rows is not a whole number of 10-row events"
        E = np.asarray(ev).reshape(-1, 10)
        assert (E == E[:, :1]).all(), "B17: training Dataset rows are not contiguous 10-row events"
        # An event can be a target in several training frames (TARGETS=all: one block per cutoff, features as of that
        # cutoff), exactly as the production binary family trains on it; each contiguous 10-row block is its own group.
        self.n_dup_blocks = len(E) - len(np.unique(E[:, 0]))
        say(f"B17: {len(E)} training blocks, {self.n_dup_blocks} repeat an event id from another frame (kept, as production)")
        self.Y = np.asarray(ytr, np.float64).reshape(-1, 10); self.nE = len(self.Y)
        k = self.Y.sum(1)
        self.init = None if init is None else np.asarray(init, np.float64).reshape(-1, 10)
        S0 = np.zeros_like(self.Y) if self.init is None else self.init
        if outc == "fit":
            self.c = np.full(self.nE, fit_outside_const(S0, self.Y))
        elif outc.startswith("col:"):
            nm = outc[4:]; assert cols is not None and nm in cols, f"B17_OUTC: no column {nm} in the cache"
            j = cols.index(nm); v = np.empty(len(Xtr), np.float64)
            for s in range(0, len(Xtr), 500000):
                v[s:s + 500000] = np.asarray(Xtr[s:s + 500000, j], dtype=np.float64)
            v = v[rows]; assert np.isfinite(v).all(), f"B17_OUTC: {nm} has non-finite values"
            self.c = v.reshape(-1, 10).mean(1)
        else:
            self.c = np.full(self.nE, float(outc))
        self.bf, self.bq = (0.8, 1) if self.bag == "row" else (1.0, 0)
        l0, _, _ = mixed_loss_grad_hess(S0, self.Y, self.c, self.m)
        say(f"B17 objective: m {self.m:g}, {self.nE:,} events ({(k == 1).mean():.4f} one click, {(k == 0).mean():.4f} none, "
            f"{int((k >= 2).sum())} multi), outside c {outc} (mean {self.c.mean():+.4f}), bagging {self.bag}"
            + (f" {self.frac:g}" if self.bag == "event" else "") + f", initial mixed loss / event {l0.mean():.5f}")

    def objective(self, ci, seed):
        rng = np.random.default_rng(1000003 * int(seed) + 7919 * int(ci) + 17)
        st = {"calls": 0, "add": None}

        def fobj(preds, data):
            s = np.asarray(preds, np.float64).reshape(-1, 10)
            assert s.shape[0] == self.nE, f"B17: objective got {s.size} scores for {self.nE} events"
            if st["add"] is None:                                       # does LightGBM's score include init_score?
                if self.init is None or np.abs(s - self.init).max() < 1e-4:
                    st["add"] = False
                elif np.abs(s).max() < 1e-12:
                    st["add"] = True
                else:
                    raise SystemExit("B17: first-iteration scores are neither init_score nor 0")
                self.say(f"  B17 cfg {ci} seed {seed}: init_score {'added by the objective' if st['add'] else 'in the scores'}")
            S = s + self.init if st["add"] else s
            loss, g, h = mixed_loss_grad_hess(S, self.Y, self.c, self.m)
            if self.bag == "event":
                keep = (rng.random(self.nE) < self.frac).astype(np.float64)[:, None]
                g = g * keep; h = h * keep
            st["calls"] += 1
            if st["calls"] % 100 == 1:
                lm, _, _, _ = mnl_parts(S, self.Y, self.c); lb, _ = bin_parts(S, self.Y)
                self.say(f"  B17 cfg {ci} seed {seed} iter {st['calls'] - 1}: mixed {loss.mean():.5f} "
                         f"mnl CE {lm.mean():.5f} bin LL/row {lb.mean() / 10:.5f}")
            return g.ravel(), h.ravel()
        return fobj


# ----------------------------------------------------------------------------------------- patched box/family.py run
H_PRM = 'prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,'
H_SEQ = '\nclass Seq(lgb.Sequence):'
H_LOOP = '\nZ = {}\n'
SUB = '''
_b17_subev = int(os.environ.get("B17_SUBEV", 0))
if _b17_subev:
    rows = rows[:10 * _b17_subev]; say(f"B17 SUBEV: first {_b17_subev} events ({len(rows):,} rows)")
'''
SETUP = '''
import mg_b17_mnlobj as _b17m
assert wts is None, "B17: row weights (ROWSEL=evalw) are not supported"
_B17 = _b17m.FamObjective(np.asarray(ytr)[rows], T["r_ev"][Rtr[rows]], None if NOINIT else init_tr[rows],
                          Xtr=Xtr, cols=cols, rows=rows, say=say)
'''


def patched_family_source(path="box/family.py"):
    src = open(path).read()
    for h in (H_PRM, H_SEQ, H_LOOP):
        assert src.count(h) == 1, f"B17: hook not found exactly once in {path}: {h.strip()[:60]}"
    src = src.replace(H_PRM, 'prm = dict(objective=_B17.objective(ci, seed), bagging_fraction=_B17.bf, '
                             'bagging_freq=_B17.bq, lambda_l2=10, verbose=-1,')
    src = src.replace(H_SEQ, SUB + H_SEQ)
    src = src.replace(H_LOOP, "\n" + SETUP + "Z = {}\n")
    return src


def run_family():
    import lightgbm as lgb
    assert int(lgb.__version__.split(".")[0]) >= 4, f"B17 needs LightGBM >= 4 (callable objective), have {lgb.__version__}"
    path = os.path.abspath("box/family.py"); code = compile(patched_family_source(path), "family.py+b17", "exec")
    if int(os.environ.get("B17_COMPILE_ONLY", 0)):
        print("B17 patched family.py compiles: PATCH_OK"); return
    sys.argv = [path]
    exec(code, {"__name__": "__main__", "__file__": path})


# --------------------------------------------------------------------------------------------------- tests and reports
def selftest():
    rng = np.random.default_rng(0)
    S = rng.normal(-2.0, 1.5, (6, 10)); Y = np.zeros((6, 10))
    Y[0, 3] = 1; Y[1, 0] = 1; Y[3, 9] = 1; Y[4, 2] = 1; Y[4, 5] = 1     # click, click, none, click, multi, none
    for c in (np.zeros(6), np.full(6, 0.7), rng.normal(0, 1, 6)):
        w = fd_check(S, Y, c)
        assert w < 1e-4, f"SELFTEST: FD mismatch {w:.2e}"
    S[2, 4] = 40.0; S[5, 1] = -40.0                                    # overflow guard
    l, g, h = mixed_loss_grad_hess(S, Y, np.zeros(6), 1.0); assert np.isfinite(l).all() and np.isfinite(g).all()
    _, P, po, _ = mnl_parts(S, Y, np.zeros(6)); assert np.allclose(P.sum(1) + po, 1)
    c = fit_outside_const(rng.normal(-2.5, 1, (4000, 10)), (rng.random((4000, 10)) < 0.02).astype(float))
    log(f"  fitted outside constant on random data {c:+.4f}")
    print("SELFTEST_OK")


def smoke():
    import lightgbm as lgb
    D = os.environ.get("DIR", "box/work/k24"); PRE = os.environ.get("PRE", "v_"); NEV = int(os.environ.get("NEV", 3000))
    T = np.load("data/train.npz")
    Rtr = np.load(f"{D}/{PRE}Rtr.npy")[:10 * NEV]; ytr = np.load(f"{D}/{PRE}ytr.npy")[:10 * NEV].astype(np.float64)
    cols = open(f"{D}/{PRE}cols.txt").read().split()
    X = np.asarray(np.load(f"{D}/{PRE}Xtr.npy", mmap_mode="r")[:10 * NEV], dtype=F32)
    pc = np.clip(X[:, cols.index("postU_pclick")].astype(np.float64), 1e-7, 1 - 1e-7); init = np.log(pc / (1 - pc))
    ev = T["r_ev"][Rtr]
    ob = FamObjective(ytr, ev, init, Xtr=X, cols=cols, rows=np.arange(len(X)))
    Y = ob.Y; k = Y.sum(1)
    pick = list(np.flatnonzero(k == 1)[:3]) + list(np.flatnonzero(k == 0)[:2])
    pick = (pick + list(range(5)))[:5]
    S = init.reshape(-1, 10)[pick] + np.random.default_rng(1).normal(0, 0.5, (5, 10))
    w = fd_check(S, Y[pick], ob.c[pick], tag=" (5 cache events)")
    assert w < 1e-4, f"SMOKE: FD mismatch {w:.2e}"
    l0 = {}
    for m in (0.0, 0.3, 0.7, 1.0):
        os.environ["B17_M"] = str(m)
        o = FamObjective(ytr, ev, init, Xtr=X, cols=cols, rows=np.arange(len(X)))
        d = lgb.Dataset(X, ytr, init_score=init, params={"verbose": -1})
        prm = dict(objective=o.objective(0, 1), bagging_fraction=o.bf, bagging_freq=o.bq, num_leaves=31,
                   min_data_in_leaf=50, feature_fraction=0.4, learning_rate=0.05, lambda_l2=10, verbose=-1, num_threads=4)
        b = lgb.train(prm, d, 20)
        sc = (b.predict(X, raw_score=True) + init).reshape(-1, 10)
        a0 = mixed_loss_grad_hess(init.reshape(-1, 10), Y, o.c, m)[0].mean(); a1 = mixed_loss_grad_hess(sc, Y, o.c, m)[0].mean()
        log(f"  smoke m={m:g}: mixed loss / event {a0:.5f} -> {a1:.5f} after 20 rounds (raw score + init)")
        assert a1 < a0, f"SMOKE: m={m} training loss did not fall"
        l0[m] = a1
    print("SMOKE_OK")


def within_auc(s, yy):
    S = s.reshape(-1, 10); Y = yy.reshape(-1, 10); has = Y.sum(1) == 1
    S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


def within_spearman(a, b):
    from scipy.stats import rankdata
    Ar = rankdata(a.reshape(-1, 10), axis=1); Br = rankdata(b.reshape(-1, 10), axis=1)
    Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
    den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
    return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())


def cmp():
    from sklearn.metrics import roc_auc_score
    D = os.environ["DIR"]; PRE = os.environ.get("PRE", "v_"); CTL = os.environ["CTL"]; B = int(os.environ.get("BOOT", 50))
    arms = [a.split(":") for a in os.environ["ARMS"].split(",") if a]
    Rva = np.load(f"{D}/{PRE}Rva.npy"); y = np.load(f"{D}/{PRE}yva.npy").astype(int)
    ev = np.load("data/train.npz")["r_ev"][Rva]; E = ev.reshape(-1, 10); assert (E == E[:, :1]).all(), "val rows not in 10-row events"
    eid = np.arange(len(E)); fold = (E[:, 0].astype(np.int64) * np.int64(2654435761) % 2**32) % 4; fr = np.repeat(fold, 10)

    def load(n):
        v = np.load(f"{D}/fam_{n}_pva_bag.npy"); r = np.load(f"{D}/fam_{n}_Rva.npy")
        assert np.array_equal(r, Rva), f"fam_{n}_Rva.npy != {PRE}Rva.npy"
        return v.astype(np.float64)
    c = load(CTL); ac = roc_auc_score(y, c); wc = within_auc(c, y)
    print(f"CTL {CTL} (m=0, box/family.py): AUC {ac:.5f} within-AUC {wc:.4f}")
    rng = np.random.default_rng(0); best = None
    for n, m in arms:
        v = load(n); a = roc_auc_score(y, v); w = within_auc(v, y)
        fd = np.array([roc_auc_score(y[fr == f], v[fr == f]) - roc_auc_score(y[fr == f], c[fr == f]) for f in range(4)])
        bs = []
        for _ in range(B):                                              # paired event bootstrap (Poisson weights)
            wt = np.repeat(rng.poisson(1.0, len(E)), 10).astype(np.float64)
            bs.append(roc_auc_score(y, v, sample_weight=wt) - roc_auc_score(y, c, sample_weight=wt))
        bs = np.array(bs); rho = within_spearman(v, c)
        print(f"CMP {n} m={m}: AUC {a:.5f} ({a - ac:+.5f}; folds {np.round(fd, 5)} {int((fd > 0).sum())}/4; boot {B} "
              f"CI [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]) within-AUC {w:.4f} ({w - wc:+.4f}) "
              f"within Spearman vs ctl {rho:.4f}")
        if best is None or a > best[1]:
            best = (n, a)
    print(f"BEST {best[0]} {best[1]:.5f}")


def verdict(path):
    t = open(path).read()
    mm = re.search(r"house refit: cand vs base ([+-]?[0-9.]+) folds .*?\((\d)/4 > 0\)", t)
    al = re.search(r"alone ([0-9.]+)\s+within-event Spearman vs pool ([0-9.]+)", t)
    if not mm:
        print(f"VERDICT B17: NO_GATE_LINE ({path})"); return
    d, k = float(mm.group(1)), int(mm.group(2))
    v = "PASS" if (d >= 1e-4 and k == 4) else ("DEAD" if d < 5e-5 else "PARK")
    print(f"VERDICT B17: {v} house {d:+.5f} ({k}/4)" + (f", alone {al.group(1)} rho vs pool {al.group(2)}" if al else "")
          + " [PASS >= +0.00010 with 4/4; DEAD < +0.00005]")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        selftest()
    elif cmd == "smoke":
        selftest(); smoke()
    elif cmd == "fam":
        run_family()
    elif cmd == "cmp":
        cmp()
    elif cmd == "verdict":
        verdict(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")
