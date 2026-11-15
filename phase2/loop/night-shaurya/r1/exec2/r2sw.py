"""Round-2 labels via the analyst's validated scorer (score_warm). Q4 / Q5 multipliers on missdecay + shuffled controls.
Usage: python r2sw.py select            -> all pre-registered settings, select split only (days 1-3) printed
       python r2sw.py confirm Q4=b Q5=a -> chosen settings + within-user shuffled controls, confirm split (days 4-5)
Writes r2_<phase>.txt (+ .done)."""
import sys, os, numpy as np, pandas as pd
from collections import defaultdict
sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import score_warm as sw
HERE = os.path.dirname(os.path.abspath(__file__)); phase = sys.argv[1]
OUT = os.path.join(HERE, f"r2_{phase}.txt"); fo = open(OUT, "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); fo.write(s + "\n"); fo.flush()

D = sw.data(); H = D["hist"]; V = D["valid"]; w = D["warm"]
UOF = {id(h): u for u, h in H.items()}
Q4B = (0.25, 0.5, 1.0); Q5A = (0.1, 0.3, 0.5); KAPPA = 10.0; KMAX = 20

# population count curve (history before the round, all users)
cs = defaultdict(list)
for u, h in H.items():
    for i, st in h.stats.items():
        if st[0] > 0: cs[i].append(st[0])
cs = {i: np.sort(np.array(v)) for i, v in cs.items()}
allc = np.sort(np.concatenate(list(cs.values())))
ge = lambda arr, k: len(arr) - np.searchsorted(arr, k, "left")
G = {k: max(ge(allc, k + 1) / max(ge(allc, k), 1), 1e-3) for k in range(1, KMAX + 1)}

def q4raw(i, c):
    k = min(c, KMAX); arr = cs[i]
    return ((ge(arr, c + 1) + KAPPA * G[k]) / (ge(arr, c) - 1 + KAPPA)) / G[k]   # leave own user out

def q5ratio(ct):
    if len(ct) < 3: return None
    return (ct[-1] - ct[-2]) / max((ct[-2] - ct[0]) / (len(ct) - 2), 3600.0)

_M = {}
def mults(u, h):
    if u in _M: return _M[u]
    ct = defaultdict(list)
    for ts, items, c in h.events:
        if c is not None: ct[c].append(ts)
    items = [i for i, st in h.stats.items() if st[0] > 0]
    rng = np.random.default_rng(abs(hash(u)) % (2 ** 32) if False else int(u[-8:], 16))   # deterministic per user
    perm = rng.permutation(len(items))
    r4 = [q4raw(i, h.stats[i][0]) for i in items]; g5 = [q5ratio(ct[i]) for i in items]
    M = {}
    for j, i in enumerate(items):
        mu = {}
        for b in Q4B:
            mu[f"Q4={b}"] = r4[j] ** b; mu[f"Q4={b}sh"] = r4[perm[j]] ** b
        for a in Q5A:
            f = lambda x: 1.0 if x is None else 1.0 / (1.0 + a * max(0.0, x - 1.0))
            mu[f"Q5={a}"] = f(g5[j]); mu[f"Q5={a}sh"] = f(g5[perm[j]])
        M[i] = mu
    _M[u] = M; return M

def rule(key, m=0.1, d=0.1):
    def pk(h, ts, valid):
        M = mults(UOF[id(h)], h); best, bs = None, None
        for it, (c, s, since, lt, lj) in h.stats.items():
            if c <= 0 or not valid(it, ts): continue
            num = c - m * (s - c)
            sc = num / (1.0 + d * since) if num > 0 else num
            if sc > 0: sc *= M[it][key]
            if bs is None or (sc, lj) > bs: best, bs = it, (sc, lj)
        return best
    return pk

def extra(df, pk, B=1000):
    """P(dLB>0), P(h2h>0), live EV (h2h gain spread over all rows) with SE and 2.5 % quantiles."""
    y = np.array([p == c for p, c in zip(pk, df.ci)], float); yr = np.array([p == c for p, c in zip(df.ref, df.ci)], float)
    on = np.array([p in s for p, s in zip(pk, df.slate)]); onr = np.array([p in s for p, s in zip(df.ref, df.slate)])
    both = on & onr & np.array([p != r for p, r in zip(pk, df.ref)])
    t = pd.DataFrame({"u": df.user_id.values, "d": y - yr, "n": 1.0, "dh": both * (y - yr), "nb": both * 1.0})
    g = t.groupby("u")[["d", "n", "dh", "nb"]].sum().to_numpy(float)
    S = g[np.random.default_rng(0).integers(0, len(g), (B, len(g)))].sum(1)
    dl = S[:, 0] / S[:, 1] * 100; hh = S[:, 2] / np.maximum(S[:, 3], 1) * 100; ev = S[:, 2] / S[:, 1] * 100
    return dict(P_dLB=(dl > 0).mean(), q_dLB=np.quantile(dl, .025), P_h2h=(hh > 0).mean(),
                h2h_new=y[both].mean() * 100 if both.any() else np.nan, h2h_md=yr[both].mean() * 100 if both.any() else np.nan,
                EV=(both * (y - yr)).mean() * 100, EV_se=ev.std(), q_EV=np.quantile(ev, .025), P_EV=(ev > 0).mean())

split = "select d1-3" if phase == "select" else "confirm d4-5"
m = (w.day <= 3) if phase == "select" else (w.day >= 4)
df = w[m.to_numpy()].reset_index(drop=True)
base = sw.compare(df, list(df.ref))
P(f"{split}: missdecay warm rows {base['rows']} users {base['users']} LB {base['LB']:.2f} on-slate {base['onslate']:.2f}")
keys = ([f"Q4={b}" for b in Q4B] + [f"Q5={a}" for a in Q5A]) if phase == "select" else sys.argv[2:] + [k + "sh" for k in sys.argv[2:]]
for k in keys:
    pk = sw.picks(rule(k), df); r = sw.compare(df, pk); e = extra(df, pk)
    P(f"{k:9s} LB {r['LB']:.2f} dLB {r['dLB']:+.2f}±{r['seLB']:.2f} P>0 {e['P_dLB']:.2f} q2.5 {e['q_dLB']:+.2f} | on-slate {r['onslate']:.2f}% "
      f"differ {r['differ']:.1f}% | h2h n={r['h2h_n']} {e['h2h_new']:.1f} vs {e['h2h_md']:.1f} d {r['h2h_d']:+.1f}±{r['se_h2h']:.1f} P>0 {e['P_h2h']:.2f} | "
      f"EVlive {e['EV']:+.2f}±{e['EV_se']:.2f} q2.5 {e['q_EV']:+.2f} P>0 {e['P_EV']:.2f}")
P("done"); fo.close(); open(OUT + ".done", "w").write("ok")
