"""E2: Q4 (count lifetime / boredom hazard) and Q5 (gap growth) as multipliers on missdecay.
Usage: python run.py select            -> emulation T=3 + round-2 days 1-3, all pre-registered settings (+ anchor at T=4)
       python run.py confirm Q4=<b> Q5=<a>  -> emulation T=4 + round-2 days 4-5, chosen settings + shuffled controls
Writes out_<phase>.txt (+ .done) next to this file.  Reuses probe.py's missdecay (r0/lever)."""
import sys, os, numpy as np, pandas as pd
from collections import defaultdict
D = "C:/ta/data"; DAY = 86400
R1 = 1736380800                 # round-1 start (emulation round)
T0 = 1736812800                 # round-2 start
HERE = os.path.dirname(os.path.abspath(__file__))
phase = sys.argv[1]
OUT = os.path.join(HERE, f"out_{phase}.txt"); fo = open(OUT, "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); fo.write(s + "\n"); fo.flush()

fb = pd.read_parquet(f"{D}/r2in/feedback_long.parquet").sort_values(["user_id", "timestamp", "event_id"])
U = defaultdict(list)  # u -> [(t, set(displayed), click or None)]  (time order, ties by event_id)
for (u, t, e), g in fb.groupby(["user_id", "timestamp", "event_id"], sort=False):
    ck = g.itemID[g.clicked == 1].tolist()
    U[u].append((t, tuple(g.itemID.tolist()), ck[0] if ck else None))
del fb

def mkvalid(path):
    c = pd.read_parquet(path); vf = dict(zip(c.itemID, c.valid_from)); vt = dict(zip(c.itemID, c.valid_to))
    return lambda i, t: i in vf and vf[i] <= t < vt[i]

def build_state(tcut):
    """per user-item stats from events with t < tcut (probe.py's loop)."""
    st = {}
    for u, E in U.items():
        d = {}
        for j, (t, ds, cc) in enumerate(E):
            if t >= tcut: break
            for i in ds:
                r = d.setdefault(i, {"c": 0, "s": 0, "since": 0, "last": -1, "lt": 0, "ct": []})
                r["s"] += 1
                if r["last"] >= 0 and i != cc: r["since"] += 1
            if cc is not None:
                r = d.setdefault(cc, {"c": 0, "s": 1, "since": 0, "last": -1, "lt": 0, "ct": []})
                r["c"] += 1; r["last"] = j; r["lt"] = t; r["since"] = 0; r["ct"].append(t)
        d = {i: r for i, r in d.items() if r["c"] > 0}
        if d: st[u] = d
    return st

# ---------------- multipliers (static per user-item; computed from history only) ----------------
def q4_table(st, kappa=10.0, kmax=20):
    """Population re-click hazard. For item i and count k: r_i(k) = P(c >= k+1 | c >= k) over OTHER users,
    Beta-smoothed (kappa) toward the global curve g(k). mult = (r_i(c) / g(c))^b."""
    cs = defaultdict(list)
    for u, d in st.items():
        for i, r in d.items(): cs[i].append(r["c"])
    cs = {i: np.sort(np.array(v)) for i, v in cs.items()}
    allc = np.sort(np.concatenate(list(cs.values())))
    ge = lambda arr, k: len(arr) - np.searchsorted(arr, k, "left")
    g = {k: max(ge(allc, k + 1) / max(ge(allc, k), 1), 1e-3) for k in range(1, kmax + 1)}
    R = {}
    for u, d in st.items():
        for i, r in d.items():
            c = r["c"]; k = min(c, kmax); arr = cs[i]
            nk = ge(arr, c) - 1; nk1 = ge(arr, c + 1)     # leave own user out (own c counts in >=c, not >=c+1)
            R[(u, i)] = ((nk1 + kappa * g[k]) / (nk + kappa)) / g[k]
    return R

def q5_ratio(r, cmin=3):
    ct = r["ct"]
    if len(ct) < cmin: return None
    gl = ct[-1] - ct[-2]; gm = max((ct[-2] - ct[0]) / (len(ct) - 2), 3600.0)
    return gl / gm

def md(r, m=0.1, dd=0.1):
    num = r["c"] - m * (r["s"] - r["c"])
    return num / (1 + dd * r["since"]) if num > 0 else num

def pick(cands, mult):
    best, bs = None, None
    for i, r, mu in cands:
        sc = md(r)
        if mult and sc > 0: sc *= mu[mult] if isinstance(mult, str) else mult(mu)
        k = (sc, r["last"])
        if bs is None or k > bs: best, bs = i, k
    return best

def ship(cands):  # anchor: most-clicked valid past click, tie -> most recent
    return max(cands, key=lambda x: (x[1]["c"], x[1]["lt"], x[1]["last"]))[0]

Q4B = (0.25, 0.5, 1.0); Q5A = (0.1, 0.3, 0.5)
def attach(st, seed=0):
    """per user-item multiplier dict incl. within-user shuffled versions (control)."""
    R4 = q4_table(st); rng = np.random.default_rng(seed); M = {}
    for u, d in st.items():
        items = list(d)
        q4raw = np.array([R4[(u, i)] for i in items])
        g5 = [q5_ratio(d[i]) for i in items]
        perm = rng.permutation(len(items))
        for j, i in enumerate(items):
            mu = {}
            for b in Q4B:
                mu[f"Q4={b}"] = q4raw[j] ** b; mu[f"Q4={b}sh"] = q4raw[perm[j]] ** b
            for a in Q5A:
                f = lambda x: 1.0 if x is None else 1.0 / (1.0 + a * max(0.0, x - 1.0))
                mu[f"Q5={a}"] = f(g5[j]); mu[f"Q5={a}sh"] = f(g5[perm[j]])
            M[(u, i)] = mu
    return M

def rows_emu(Td, valid):
    T = R1 + int(Td * DAY); st = build_state(T); M = attach(st)
    W = []
    for u, E in U.items():
        d = st.get(u)
        if not d: continue
        for (t, ds, cc) in E:
            if t < T or cc is None: continue
            cands = [(i, r, M[(u, i)]) for i, r in d.items() if valid(i, t)]
            if cands: W.append((u, cc, set(ds), cands))
    return W

def rows_r2(lo, hi, valid):
    st = build_state(T0); M = attach(st)
    lab = pd.read_csv(f"{D}/labels/r2_labels.csv", dtype={"timestamp": np.int64})
    lab = lab[(lab.timestamp >= T0 + lo * DAY) & (lab.timestamp < T0 + hi * DAY)]
    x = pd.read_parquet(f"{D}/r2in/x_pred.parquet")
    slate = lab.groupby("event_id").itemID.apply(set)
    cl = lab[lab.clicked == 1].groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"), ci=("itemID", "first"))
    rows = cl.reset_index().merge(x, on=["user_id", "timestamp"], how="inner")
    W = []
    for u, t, ci, ev in zip(rows.user_id, rows.timestamp, rows.ci, rows.event_id):
        d = st.get(u)
        if not d: continue
        cands = [(i, r, M[(u, i)]) for i, r in d.items() if valid(i, t)]
        if cands: W.append((u, ci, slate[ev], cands))
    return W

def stats(W, base, pk, B=1000, seed=0):
    users = np.array([w[0] for w in W]); uid, inv = np.unique(users, return_inverse=True); nu = len(uid)
    BI = np.random.default_rng(seed).integers(0, nu, (B, nu))
    hb = np.array([b == w[1] for b, w in zip(base, W)], float); ob = np.array([b in w[2] for b, w in zip(base, W)], float)
    h = np.array([p == w[1] for p, w in zip(pk, W)], float); o = np.array([p in w[2] for p, w in zip(pk, W)], float)
    ch = np.array([p != b for p, b in zip(pk, base)]); both = ch & (o == 1) & (ob == 1)
    agg = lambda v: np.bincount(inv, v, nu)[BI].sum(1)
    n_b = agg(np.ones(len(W)))
    dl = agg(h - hb) / n_b * 100
    dh_live = agg(np.where(both, h - hb, 0)) / n_b * 100          # h2h gain spread over all rows
    nb = agg(both.astype(float)); hh = agg(np.where(both, h - hb, 0)) / np.maximum(nb, 1) * 100
    N = len(W)
    return dict(n=N, LB_base=hb.mean() * 100, os_base=ob.mean() * 100, LB=h.mean() * 100, os_new=o.mean() * 100,
                dLB=(h - hb).mean() * 100, se=dl.std(), P_dLB=(dl > 0).mean(), lo_dLB=np.quantile(dl, 0.025),
                changed=ch.mean() * 100, h2h_n=int(both.sum()),
                h2h_new=h[both].mean() * 100 if both.any() else np.nan, h2h_base=hb[both].mean() * 100 if both.any() else np.nan,
                h2h_d=(h[both] - hb[both]).mean() * 100 if both.any() else np.nan, h2h_se=hh.std(), P_h2h=(hh > 0).mean(),
                EV=np.where(both, h - hb, 0).mean() * 100, EV_se=dh_live.std(), lo_EV=np.quantile(dh_live, 0.025))

def line(name, s):
    return (f"{name:12s} n={s['n']} LB {s['LB']:.2f} (base {s['LB_base']:.2f}) dLB {s['dLB']:+.2f}±{s['se']:.2f} P>0 {s['P_dLB']:.2f} "
            f"q2.5 {s['lo_dLB']:+.2f} | on-slate {s['os_new']:.2f}% vs {s['os_base']:.2f}% changed {s['changed']:.1f}% | "
            f"h2h n={s['h2h_n']} {s['h2h_new']:.1f} vs {s['h2h_base']:.1f} d {s['h2h_d']:+.1f}±{s['h2h_se']:.1f} P>0 {s['P_h2h']:.2f} | "
            f"EVlive {s['EV']:+.2f}±{s['EV_se']:.2f} q2.5 {s['lo_EV']:+.2f}")

v1 = mkvalid(f"{D}/r1in/catalog.parquet"); v2 = mkvalid(f"{D}/r2in/catalog.parquet")
if phase == "select":
    splits = [("emuT3", lambda: rows_emu(3.0, v1)), ("r2d1-3", lambda: rows_r2(0, 3, v2))]
    keys = [f"Q4={b}" for b in Q4B] + [f"Q5={a}" for a in Q5A]
    W4 = rows_emu(4.0, v1)                                         # anchor only (baseline rules, no candidate rule)
    sh4 = [ship(c) for *_, c in W4]; md4 = [pick(c, None) for *_, c in W4]
    s = stats(W4, sh4, sh4)
    P(f"ANCHOR emuT4 shipped(most-clicked, tie recent): n={s['n']} on-slate {s['os_base']:.2f} LB {s['LB_base']:.2f}  (target 93.06 / 53.69)")
    P(line("md-vs-ship T4", stats(W4, sh4, md4)))
    del W4
else:
    splits = [("emuT4", lambda: rows_emu(4.0, v1)), ("r2d4-5", lambda: rows_r2(3, 5, v2))]
    sel = sys.argv[2:]
    keys = sel + [k + "sh" for k in sel]
for nm, f in splits:
    W = f(); base = [pick(c, None) for *_, c in W]
    if nm.startswith("emu"):
        sh = [ship(c) for *_, c in W]; P(line(f"{nm} md-vs-ship", stats(W, sh, base)))
    else:
        s = stats(W, base, base); P(f"{nm} missdecay warm rows n={s['n']} LB {s['LB_base']:.2f} on-slate {s['os_base']:.2f}")
    for k in keys:
        P(line(f"{nm} {k}", stats(W, base, [pick(c, k) for *_, c in W])))
P("done"); fo.close(); open(OUT + ".done", "w").write("ok")
