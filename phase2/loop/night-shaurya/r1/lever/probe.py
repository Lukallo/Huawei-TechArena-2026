"""r1 lever finder: which favourite among several (choice-modelling angles) vs missdecay.
SELECT split only (round-2 days 1-3). Uses the validated scorer r0/analyst/score_warm.py.
H1 inertia vs variety-seeking (per-user P(next click == last click), own history) gate on the last-clicked item.
H2 loyalty concentration (normalised entropy of the user's click distribution) gate: concentrated -> raw count top,
   spread -> rotation (largest long-run-share minus recent-share deficit, McAlister satiation).
H3 conditional-on-click choice share (Luce/BT among favourites): missdecay with misses counted ONLY on events where
   another of the user's favourites was clicked (no-click and outside-item events dropped).
Usage: python probe.py  -> probe_out.txt"""
import sys, os, math, numpy as np, pandas as pd
sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import score_warm as sw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_out.txt")
fo = open(OUT, "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); fo.write(s + "\n"); fo.flush()

D = sw.data(); W = D['warm']; H, V = D['hist'], D['valid']
sel = W[W.day <= 3].reset_index(drop=True)          # never touch days 4-5
# pre-row computable segment: >= 3 distinct valid past-click items at row time
ncand = np.array([sum(1 for it, s in H[u].stats.items() if s[0] > 0 and V(it, t))
                  for u, t in zip(sel.user_id, sel.timestamp)])
# diagnostic only (uses the realised slate): >= 3 valid past clicks on the slate
nslate = np.array([sum(1 for it, s in H[u].stats.items() if s[0] > 0 and V(it, t) and it in sl)
                   for u, t, sl in zip(sel.user_id, sel.timestamp, sel.slate)])
SEGS = [('all', np.ones(len(sel), bool)), ('cand>=3', ncand >= 3), ('slate>=3(diag)', nslate >= 3)]
P(f"select rows {len(sel)}; cand>=3 {int((ncand>=3).sum())}; slate>=3 {int((nslate>=3).sum())}")

def run(name, fn):
    pk = [fn(H[u], t, V) for u, t in zip(sel.user_id, sel.timestamp)]
    pk = [r if p is None else p for p, r in zip(pk, sel.ref)]
    pk = np.array(pk, object)
    for sn, m in SEGS:
        r = sw.compare(sel[m].reset_index(drop=True), list(pk[m]))
        P(f"{name:34s} {sn:15s} n={r['rows']:6d} differ={r['differ']:5.1f}% on={r['onslate']:6.2f}/{r['onslate_ref']:6.2f} "
          f"LB={r['LB']:6.2f} dLB={r['dLB']:+6.2f}±{r['seLB']:.2f} z={r['z']:+5.1f} "
          f"h2h n={r['h2h_n']} d={r['h2h_d']:+6.2f}±{r['se_h2h']:.2f}")

def md_scores(h, ts, valid, m=0.1, d=0.1):
    out = {}
    for it, (c, s, since, lt, lj) in h.stats.items():
        if c <= 0 or not valid(it, ts):
            continue
        num = c - m * (s - c)
        out[it] = (num / (1.0 + d * since) if num > 0 else num, lj)
    return out

# ---------------- per-user features (history is frozen -> cache by user object)
F = {}
def feats(h):
    f = F.get(id(h))
    if f is not None:
        return f
    clicks = [c for _, _, c in h.events if c is not None]
    n = len(clicks)
    stay = sum(1 for a, b in zip(clicks, clicks[1:]) if a == b)
    cnt = {}
    for c in clicks:
        cnt[c] = cnt.get(c, 0) + 1
    k = len(cnt)
    ent = -sum(v / n * math.log(v / n) for v in cnt.values()) if n else 0.0
    hn = ent / math.log(k) if k > 1 else 0.0
    # conditional-on-click stats among favourites (favourites = items the user ever clicked)
    fav = set(cnt)
    L, Ls = {}, {}
    for _, items, c in h.events:
        if c is None:
            continue
        for it in items:
            if it != c and it in fav:
                L[it] = L.get(it, 0) + 1
                Ls[it] = Ls.get(it, 0) + 1
        Ls[c] = 0
    f = F[id(h)] = dict(clicks=clicks, n=n, stay=stay, cnt=cnt, hn=hn, L=L, Ls=Ls,
                        last=clicks[-1] if clicks else None)
    return f

# population stay rate (for shrinkage)
tot_s = tot_n = 0
for h in H.values():
    f = feats(h); tot_s += f['stay']; tot_n += max(f['n'] - 1, 0)
P0 = tot_s / tot_n
P(f"population P(next click == last click) = {P0:.3f}")

def pstay(f, k=5):
    return (f['stay'] + k * P0) / (max(f['n'] - 1, 0) + k)

# ---------------- H1 inertia / variety-seeking gate
def h1(hi, lo, minn=4):
    def fn(h, ts, valid):
        f = feats(h)
        if f['n'] < minn or f['last'] is None:
            return None
        sc = md_scores(h, ts, valid)
        if len(sc) < 2:
            return None
        ps = pstay(f)
        last = f['last']
        top = max(sc, key=sc.get)
        if ps >= hi and last in sc:
            return last                      # inertial: re-pick the last choice
        if ps <= lo and top == last:         # variety seeker: switch away from the last choice
            rest = {i: v for i, v in sc.items() if i != last}
            return max(rest, key=rest.get)
        return None
    return fn

# ---------------- H2 concentration gate
def h2(thr, K=5, mode='deficit'):
    def fn(h, ts, valid):
        f = feats(h)
        sc = md_scores(h, ts, valid)
        if len(sc) < 2:
            return None
        if f['hn'] < (1 - thr):              # concentrated: raw count top (tie -> md score)
            return max(sc, key=lambda i: (h.stats[i][0], sc[i]))
        if f['hn'] > thr:                    # spread: rotate
            rec = f['clicks'][-K:]
            n = f['n']
            def deficit(i):
                return (f['cnt'].get(i, 0) / n - rec.count(i) / len(rec), sc[i])
            if mode == 'deficit':
                return max(sc, key=deficit)
            # 'notrecent': best md item not in the last K clicks
            rest = {i: v for i, v in sc.items() if i not in rec}
            return max(rest, key=rest.get) if rest else None
        return None
    return fn

# ---------------- H3 conditional-on-click share
def h3(lam, dl, blend=0.0):
    def fn(h, ts, valid):
        f = feats(h)
        best, bs = None, None
        for it, (c, s, since, lt, lj) in h.stats.items():
            if c <= 0 or not valid(it, ts):
                continue
            l = f['L'].get(it, 0); ls = f['Ls'].get(it, 0)
            num = c - lam * l - blend * (s - c - l)
            sc = (num / (1.0 + dl * ls) if num > 0 else num, lj)
            if bs is None or sc > bs:
                best, bs = it, sc
        return best
    return fn

# ---------------- random control
rng = np.random.default_rng(1)
RM = {}
def ctrl(h, ts, valid):
    sc = md_scores(h, ts, valid)
    if not sc:
        return None
    def key(i):
        k = (id(h), i)
        if k not in RM:
            RM[k] = rng.uniform(0.9, 1.1)
        v = sc[i][0]
        return (v * RM[k] if v > 0 else v, sc[i][1])
    return max(sc, key=key)

which = sys.argv[1:] or ['ctrl', 'h1', 'h2', 'h3']
if 'ctrl' in which:
    run('missdecay (self)', sw.missdecay)
    run('control U(0.9,1.1) mult', ctrl)
if 'h1' in which:
    for hi, lo in [(0.5, 0.0), (0.4, 0.0), (0.6, 0.0), (1.1, 0.15), (1.1, 0.25), (0.5, 0.2)]:
        run(f'H1 inertia hi={hi} lo={lo}', h1(hi, lo))
if 'h2' in which:
    for thr in [0.7, 0.8, 0.9]:
        run(f'H2 entropy thr={thr} deficit', h2(thr))
        run(f'H2 entropy thr={thr} notrecent', h2(thr, mode='notrecent'))
if 'h3' in which:
    for lam, dl in [(0.1, 0.1), (0.2, 0.1), (0.3, 0.1), (0.5, 0.1), (0.2, 0.0), (0.2, 0.3), (0.3, 0.3)]:
        run(f'H3 condshare lam={lam} d={dl}', h3(lam, dl))
    for lam, bl in [(0.2, 0.05), (0.3, 0.05)]:
        run(f'H3 condshare lam={lam} d=0.1 out={bl}', h3(lam, 0.1, bl))
open(OUT + '.done', 'w').write('done\n')
