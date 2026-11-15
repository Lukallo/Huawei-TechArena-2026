import sys; sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import score_warm as sw, numpy as np, pandas as pd, time
pd.set_option('display.width', 250)
D = sw.data(); H, V = D['hist'], D['valid']; w = D['warm']
T0h = min(e[0] for h in H.values() for e in h.events); R1 = T0h + 3 * 86400
X0 = int(pd.read_parquet(f'{sw.R2IN}/x_pred.parquet', columns=['timestamp']).timestamp.min())
CUT = X0 + 36 * 3600


def ms(v, m=0.1):
    c, s, since = v[0], v[1], v[2]; num = c - m * (s - c); return num / (1 + 0.1 * since) if num > 0 else num


# --- Fable's build_table, verbatim logic
def build_table(cap=(6, 6, 6), clicked_only=True):
    N = {}; K = {}
    for h in H.values():
        st = {}
        for (t, its, c) in h.events:
            ds = list(its)
            if c is not None and c not in ds: ds.append(c)
            if t >= R1 and (c is not None or not clicked_only):
                for it in ds:
                    d = st.get(it)
                    if d and d[0] > 0:
                        key = (min(d[0], cap[0]), min(d[1] - d[0], cap[1]), min(d[2], cap[2]))
                        N[key] = N.get(key, 0) + 1; K[key] = K.get(key, 0) + (it == c)
            for it in ds:
                d = st.setdefault(it, [0, 0, 0]); d[1] += 1
                if d[0] > 0 and it != c: d[2] += 1
            if c is not None: d = st[c]; d[0] += 1; d[2] = 0
    return N, K


CAP, ALPHA = (6, 6, 6), 20
N, K = build_table(CAP, False); P0 = sum(K.values()) / sum(N.values())


def rate(v):
    key = (min(v[0], CAP[0]), min(v[1] - v[0], CAP[1]), min(v[2], CAP[2]))
    return round((K.get(key, 0) + ALPHA * P0) / (N.get(key, 0) + ALPHA), 4)


def m152(ts): return 0.2 if ts < CUT else 0.1


def primary(h, ts, valid):
    best = None; bs = None
    for it, v in h.stats.items():
        if v[0] <= 0 or not valid(it, ts): continue
        sc = (rate(v), ms(v), v[4])
        if bs is None or sc > bs: best, bs = it, sc
    return best


def top3(h, ts, valid):
    cand = sorted(((ms(v), v[4], it) for it, v in h.stats.items() if v[0] > 0 and valid(it, ts)), reverse=True)[:3]
    if len(cand) < 2: return None
    return max(cand, key=lambda x: (rate(h.stats[x[2]]), x[0], x[1]))[2]


RNG = [np.random.default_rng(0)]


def control(h, ts, valid):
    its = [it for it, v in h.stats.items() if v[0] > 0 and valid(it, ts)]
    keys = [(rate(h.stats[i]), ms(h.stats[i]), h.stats[i][4]) for i in its]
    perm = RNG[0].permutation(len(its))
    return its[max(range(len(its)), key=lambda k: keys[perm[k]])]


def r152(h, ts, valid): return sw.missdecay(h, ts, valid, m=m152(ts))


def c1(h, ts, valid):
    best = None; bs = None; m = m152(ts)
    for it, v in h.stats.items():
        if v[0] <= 0 or not valid(it, ts): continue
        sc = (rate(v), ms(v, m), v[4])
        if bs is None or sc > bs: best, bs = it, sc
    return best


def c2(h, ts, valid): return r152(h, ts, valid) if ts < CUT else primary(h, ts, valid)


out = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)


P(f"T0_hist {T0h} R1 {R1} X0 {X0} CUT {CUT} cells {len(N)} p0 {P0:.4f}")
cols = ['rows', 'differ', 'onslate', 'LB', 'LB_ref', 'dLB', 'seLB', 'z', 'h2h_n', 'h2h_d', 'se_h2h']
PK = {}
for name, fn in [('primary', primary), ('top3', top3), ('control', control), ('r152', r152), ('C1', c1), ('C2', c2)]:
    RNG[0] = np.random.default_rng(0)
    pk = np.array(sw.picks(fn, w), object); PK[name] = pk
    res = {}
    for sn, m in [('d1-3', w.day <= 3), ('d4-5', w.day >= 4), ('pooled', w.day > 0)]:
        m = m.to_numpy(); res[sn] = sw.compare(w[m].reset_index(drop=True), list(pk[m]))
    P(f"\n== {name} vs missdecay\n" + pd.DataFrame(res).T[cols].round(2).to_string())

# (a) time-since-start split vs missdecay
early = (w.timestamp < CUT).to_numpy()
for name in ['primary', 'top3', 'r152']:
    res = {}
    for sn, m in [('0-36h', early), ('36h+', ~early)]:
        res[sn] = sw.compare(w[m].reset_index(drop=True), list(PK[name][m]))
    P(f"\n== (a) {name} by time\n" + pd.DataFrame(res).T[cols].round(2).to_string())

# (b) paired vs #152
w2 = w.copy(); w2['ref'] = PK['r152']
for name in ['primary', 'top3', 'C1', 'C2']:
    res = {}
    for sn, m in [('d1-3', w.day <= 3), ('d4-5', w.day >= 4), ('pooled', w.day > 0), ('0-36h', early), ('36h+', ~early)]:
        m = np.asarray(m); res[sn] = sw.compare(w2[m].reset_index(drop=True), list(PK[name][m]))
    P(f"\n== (b) {name} vs #152\n" + pd.DataFrame(res).T[cols].round(2).to_string())

for name, fn in [('missdecay', sw.missdecay), ('primary', primary), ('top3', top3), ('r152', r152), ('C1', c1)]:
    P(f"total_realised {name}: {sw.total_realised(fn)}")
open(r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r2/exec4/results.txt", 'w').write('\n'.join(out))
open(r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r2/exec4/DONE", 'w').write('ok')
