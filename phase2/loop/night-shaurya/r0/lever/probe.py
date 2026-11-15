"""Lever finder L1 probes vs missdecay on round-2 labels, days 1-3 (SELECT split only).
History = r2in/feedback_long (frozen at round start, strictly before every round-2 row).
Warm row = clicked x_pred row (days 1-3) whose user has >= 1 past click valid at the row time.
hit = pick == clicked item; off-slate pick = loss.  Usage: python probe.py  (writes probe_out.txt next to it)."""
import sys, os, numpy as np, pandas as pd
from collections import defaultdict
D = "C:/ta/data"
T0 = 1736812800; T3 = T0 + 3 * 86400; R1 = 1736380800  # round-2 start, end of day 3, round-1 start
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_out.txt")
fo = open(OUT, "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); fo.write(s + "\n"); fo.flush()

fb = pd.read_parquet(f"{D}/r2in/feedback_long.parquet")
cat = pd.read_parquet(f"{D}/r2in/catalog.parquet")
vf = dict(zip(cat.itemID, cat.valid_from)); vt = dict(zip(cat.itemID, cat.valid_to))
def valid(i, t): return i in vf and vf[i] <= t < vt[i]

# ---- per-user event list, time order (ties by event_id, as stable as the solution's sort) ----
fb = fb.sort_values(["user_id", "timestamp", "event_id"])
ev = fb.groupby(["user_id", "timestamp", "event_id"], sort=False)
U = defaultdict(list)  # u -> [(t, set(displayed), clicked or None)]
for (u, t, e), g in ev:
    it = g.itemID.tolist(); ck = g.itemID[g.clicked == 1].tolist()
    U[u].append((t, set(it), ck[0] if ck else None))

# ---- per user-item stats (missdecay's c, s, since, last-click index) + click times ----
st = {}  # u -> {i: dict}
for u, E in U.items():
    d = {}
    for j, (t, ds, cc) in enumerate(E):
        for i in ds:
            r = d.setdefault(i, {"c": 0, "s": 0, "since": 0, "last": -1, "ct": [], "rd": 0})
            r["s"] += 1
            if r["last"] >= 0 and i != cc: r["since"] += 1
            if t >= R1: r["rd"] += 1                     # displays in the last (pooled) round
        if cc is not None:
            r = d[cc]; r["c"] += 1; r["last"] = j; r["since"] = 0; r["ct"].append(t)
    st[u] = {i: r for i, r in d.items() if r["c"] > 0}
nrd = {u: sum(1 for t, _, _ in E if t >= R1) for u, E in U.items()}  # user's events in the last round

# ---- population item repeat curve (leave-own-user-out at use time) ----
n1 = defaultdict(int); n2 = defaultdict(int)
for u, d in st.items():
    for i, r in d.items():
        n1[i] += 1; n2[i] += r["c"] >= 2

# ---- labelled rows: days 1-3, clicked, mapped by (user, ts) ----
lab = pd.read_csv(f"{D}/labels/r2_labels.csv", dtype={"timestamp": np.int64})
lab = lab[(lab.timestamp >= T0) & (lab.timestamp < T3)]
x = pd.read_parquet(f"{D}/r2in/x_pred.parquet")
x = x[(x.timestamp >= T0) & (x.timestamp < T3)]
slate = lab.groupby("event_id").itemID.apply(set)
cl = lab[lab.clicked == 1].groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"), ci=("itemID", "first"))
rows = cl.reset_index().merge(x, on=["user_id", "timestamp"], how="inner")
rows["slate"] = rows.event_id.map(slate)
ours = pd.read_csv(f"{D}/labels/r2_ours_submitted_model_r2riv.csv", dtype=str).set_index("rowid").itemID
rows["sub"] = rows.rowid.map(ours)

def md(r, m=0.1, dd=0.1):
    num = r["c"] - m * (r["s"] - r["c"])
    return num / (1 + dd * r["since"]) if num > 0 else num

def pick(cands, u, t, mult):
    best, bs = None, None
    for i, r in cands:
        sc = md(r)
        if mult is not None and sc > 0: sc *= mult(u, i, r, t)
        k = (sc, r["last"])
        if bs is None or k > bs: best, bs = i, k
    return best

W = []  # warm rows
for u, t, ci, sl, sub in zip(rows.user_id, rows.timestamp, rows.ci, rows.slate, rows["sub"]):
    d = st.get(u)
    if not d: continue
    cands = [(i, r) for i, r in d.items() if valid(i, t)]
    if cands: W.append((u, t, ci, sl, sub, cands))
users = np.array([w[0] for w in W]); uid, uinv = np.unique(users, return_inverse=True)
P(f"clicked x_pred rows days1-3 mapped: {len(rows)}; warm (valid past click): {len(W)}; users {len(uid)}")
base = [pick(c, u, t, None) for (u, t, ci, sl, sub, c) in W]
hb = np.array([b == w[2] for b, w in zip(base, W)], float)
ob = np.array([b in w[3] for b, w in zip(base, W)], float)
P(f"missdecay warm-row hit (LB) {hb.mean()*100:.2f}  on-slate {ob.mean()*100:.2f}%  on-slate score {hb.sum()/ob.sum()*100:.2f}"
  f"  pick==our r2 submitted item {np.mean([b == w[4] for b, w in zip(base, W)])*100:.1f}%")
rng = np.random.default_rng(0); BI = rng.integers(0, len(uid), (1000, len(uid)))

def report(name, mult):
    pk = [pick(c, u, t, mult) for (u, t, ci, sl, sub, c) in W]
    h = np.array([p == w[2] for p, w in zip(pk, W)], float)
    o = np.array([p in w[3] for p, w in zip(pk, W)], float)
    d = h - hb; g = np.bincount(uinv, d, len(uid))
    se = (g[BI].sum(1) / len(W) * 100).std()
    ch = np.array([p != b for p, b in zip(pk, base)])
    both = ch & (o == 1) & (ob == 1)
    gb = np.bincount(uinv, np.where(both, d, 0.0), len(uid)); nb_ = np.bincount(uinv, both.astype(float), len(uid))
    hse = (gb[BI].sum(1) / np.maximum(nb_[BI].sum(1), 1) * 100).std()
    hh = f"h2h n={both.sum()} new {h[both].mean()*100:.1f} vs md {hb[both].mean()*100:.1f} (diff SE {hse:.1f})" if both.sum() else "h2h n=0"
    flag = "PASS" if d.mean() * 100 >= 0.2 and d.mean() * 100 >= 2 * se else "fail"
    P(f"{name:34s} dLB {d.mean()*100:+.2f} (SE {se:.2f}) [{flag}]  changed {ch.mean()*100:.1f}%  on-slate {o.mean()*100:.2f}% vs {ob.mean()*100:.2f}%  {hh}")
    return pk

# ===== H1: Benson-style time lifetime / overdue (user's own inter-click period) =====
def h1(alpha, mode):
    def f(u, i, r, t):
        ct = r["ct"]
        if len(ct) < 2: return 1.0
        gap = max((ct[-1] - ct[0]) / (len(ct) - 1), 3600.0)
        od = (t - ct[-1]) / gap                               # elapsed / own period
        if mode == "dying": return 1.0 / (1.0 + alpha * max(0.0, od - 1.0))
        if mode == "due": return 1.0 + alpha * np.exp(-abs(np.log(max(od, 1e-3))))  # bonus peaks at od = 1
        if mode == "growth":                                  # Benson: gaps lengthen before abandonment
            if len(ct) < 3: return 1.0
            gl = ct[-1] - ct[-2]; ge = max((ct[-2] - ct[0]) / (len(ct) - 2), 3600.0)
            return 1.0 / (1.0 + alpha * max(0.0, gl / ge - 1.0))
    return f
# ===== H2: item repeat curve, population P(>=2 clicks | >=1 click), leave-own-user-out, Beta(2,4)-smoothed =====
def h2(beta):
    def f(u, i, r, t):
        a1 = n1[i] - 1; a2 = n2[i] - (r["c"] >= 2)
        q = (a2 + 2.0) / (a1 + 6.0)
        return (q / 0.33) ** beta
    return f
# ===== H3: still offered by rivals: share of the user's last-round events that displayed the item =====
def h3(beta, a=1.0):
    def f(u, i, r, t):
        return ((r["rd"] + a) / (nrd.get(u, 0) + 2 * a)) ** beta
    return f

which = sys.argv[1:] or ["h1", "h2", "h3"]
def h1g(alpha, cmin, lastk):
    def f(u, i, r, t):
        ct = r["ct"]
        if len(ct) < cmin: return 1.0
        gl = ct[-1] - ct[-1 - lastk]
        ge = max((ct[-1 - lastk] - ct[0]) / (len(ct) - 1 - lastk), 3600.0)
        return 1.0 / (1.0 + alpha * max(0.0, gl / (lastk * ge) - 1.0))
    return f
if "h1g" in which:
    for al, cm, lk in ((0.3, 3, 1), (0.5, 3, 1), (0.3, 4, 1), (0.3, 4, 2)):
        report(f"H1g growth a={al} cmin={cm} k={lk}", h1g(al, cm, lk))
if "h1" in which:
    for mode in ("dying", "due", "growth"):
        for al in (0.1, 0.3, 1.0):
            report(f"H1 {mode} a={al}", h1(al, mode))
if "h2" in which:
    for b in (0.25, 0.5, 1.0):
        report(f"H2 itemrepeat beta={b}", h2(b))
if "h3" in which:
    for b in (0.25, 0.5, 1.0):
        report(f"H3 lastround-display beta={b}", h3(b))
# shuffled control for whichever is best is run by the executor; here: random multiplier control
rr = np.random.default_rng(1)
report("CONTROL random mult U(0.8,1.2)", lambda u, i, r, t: rr.uniform(0.8, 1.2))
P("done"); fo.close()
open(OUT + ".done", "w").write("ok")
