"""r3 lever finder probes: warm rows t >= T0+36h, user half 0 only (md5(user_id) % 2 == 0). Ref = missdecay m0.1 d0.1
(= #152's rule on these rows)."""
import sys, hashlib, itertools, numpy as np, pandas as pd
sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import score_warm as sw
pd.set_option('display.width', 250)
D = sw.data(); w = D['warm']
T0 = int(pd.read_parquet('C:/ta/data/r2in/x_pred.parquet').timestamp.min())
half = np.array([int(hashlib.md5(str(u).encode()).hexdigest(), 16) % 2 for u in w.user_id])
msk = (w.timestamp >= T0 + 36 * 3600).to_numpy() & (half == 0)
W = w[msk].reset_index(drop=True)
print('T0', T0, 'rows', len(W), 'users', W.user_id.nunique(), 'all warm', len(w))
cols = ['rows', 'differ', 'onslate', 'onslate_ref', 'LB', 'LB_ref', 'dLB', 'seLB', 'z', 'h2h_n', 'h2h_d', 'se_h2h']
out = {}
def run(name, f):
    out[name] = sw.compare(W, sw.picks(f, W)); print(name, {k: round(out[name][k], 3) for k in ['dLB', 'seLB', 'h2h_d', 'se_h2h', 'onslate']}, flush=True)

def md(m, d):
    return lambda h, ts, v: sw.missdecay(h, ts, v, m=m, d=d)

# H1: (m, d) grid post-36h (d never tuned in this loop)
if 'H1' in sys.argv:
    for m, d in itertools.product([0.05, 0.1, 0.15, 0.2], [0.0, 0.05, 0.2, 0.4]):
        if (m, d) != (0.1, 0.1): run(f'H1 m{m} d{d}', md(m, d))

# H2: Copeland on co-displays among top-K missdecay candidates
PW = {}
def pairs(u, h):
    if u in PW: return PW[u]
    P = {}
    for ts, items, c in h.events:
        if c is None: continue
        for it in items:
            if it != c:
                P[(c, it)] = P.get((c, it), 0) + 1
    PW[u] = P; return P
def scores_md(h, ts, valid, m=0.1, d=0.1):
    L = []
    for it, (c, s, since, lt, lj) in h.stats.items():
        if c <= 0 or not valid(it, ts): continue
        num = c - m * (s - c)
        L.append(((num / (1.0 + d * since) if num > 0 else num, lj), it))
    L.sort(reverse=True); return L
UID = {}
def copeland(K, margin):
    def f(h, ts, valid):
        L = scores_md(h, ts, valid)
        if len(L) < 2: return None
        top = [it for _, it in L[:K]]
        P = pairs(id(h), h)
        best = top[0]
        # challenger replaces leader only if it beats leader head-to-head by >= margin wins and beats every other top-K
        for ch in top[1:]:
            a, b = P.get((ch, best), 0), P.get((best, ch), 0)
            if a - b >= margin and all(P.get((ch, o), 0) >= P.get((o, ch), 0) for o in top if o != ch):
                best = ch
        return best
    return f
if 'H2' in sys.argv:
    for K, mg in [(2, 1), (2, 2), (3, 1), (3, 2), (5, 2)]:
        run(f'H2 copeland K{K} margin{mg}', copeland(K, mg))

# H3: Beta-shrunk co-display conditional win rate: score = (c + a*p0) / (s + a) with since-decay, p0 = user's CTR
def ctr(a, d):
    def f(h, ts, valid):
        st = h.stats; C = sum(x[0] for x in st.values()); S = sum(x[1] for x in st.values() if x[0] > 0)
        p0 = C / max(S, 1)
        best, bs = None, None
        for it, (c, s, since, lt, lj) in st.items():
            if c <= 0 or not valid(it, ts): continue
            sc = ((c + a * p0) / (s + a) / (1.0 + d * since), lj)
            if bs is None or sc > bs: best, bs = it, sc
        return best
    return f
if 'H3' in sys.argv:
    for a, d in [(2, 0.1), (5, 0.1), (10, 0.1), (20, 0.1), (5, 0.0)]:
        run(f'H3 ctr a{a} d{d}', ctr(a, d))

# control: random among top-2
if 'CTRL' in sys.argv:
    rng = np.random.default_rng(1)
    def rnd(h, ts, valid):
        L = scores_md(h, ts, valid)
        return L[rng.integers(min(2, len(L)))][1] if L else None
    run('CTRL random top2', rnd)
print(pd.DataFrame(out).T.round(3)[cols].to_string())
