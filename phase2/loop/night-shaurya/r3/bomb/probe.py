"""r3 bomb finder: what changes for warm rows when every rival re-offers the user's past clicks (round 4).
Round-2 labels, user half 0 (md5(user_id) % 2 == 0). Ref = #152's rule (missdecay m0.2 for t < T0+36h, m0.1 after).
Usage: python probe.py [half]   (default 0)"""
import sys, hashlib, numpy as np, pandas as pd
sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import score_warm as sw
pd.set_option('display.width', 250)
HALF = int(sys.argv[1]) if len(sys.argv) > 1 else 0
D = sw.data(); H, V = D['hist'], D['valid']; w = D['warm']
T0 = int(pd.read_parquet('C:/ta/data/r2in/x_pred.parquet', columns=['timestamp']).timestamp.min())
CUT = T0 + 36 * 3600
half = np.array([int(hashlib.md5(str(u).encode()).hexdigest(), 16) % 2 for u in w.user_id])
W = w[half == HALF].reset_index(drop=True)


def msc(v, m):
    c, s, since = v[0], v[1], v[2]; num = c - m * (s - c)
    return num / (1 + 0.1 * since) if num > 0 else num


def ranked(h, ts, m):
    L = [((msc(v, m), v[4]), it) for it, v in h.stats.items() if v[0] > 0 and V(it, ts)]
    L.sort(reverse=True); return [it for _, it in L]


def m152_list(h, ts): return ranked(h, ts, 0.2 if ts < CUT else 0.1)


def p152(h, ts, valid):
    L = m152_list(h, ts); return L[0] if L else None


def rankk(k):
    def f(h, ts, valid):
        L = m152_list(h, ts); return L[k] if len(L) > k else (L[-1] if L else None)
    return f


def mostclicked(h, ts, valid): return sw.mostclicked(h, ts, valid)


def recent(h, ts, valid):
    L = [(v[4], it) for it, v in h.stats.items() if v[0] > 0 and valid(it, ts)]
    return max(L)[1] if L else None


def r3rule(h, ts, valid): return sw.missdecay(h, ts, valid)


# reference column = #152's rule
W['ref'] = [p152(H[u], t, None) for u, t in zip(W.user_id, W.timestamp)]
print(f'half {HALF}: warm rows {len(W)}, users {W.user_id.nunique()}')

# ---------------------------------------------------------------- A. descriptive by k (MEASURED)
recs = []
for u, t, sl, ci, ref in zip(W.user_id, W.timestamp, W.slate, W.ci, W.ref):
    L = m152_list(H[u], t)
    ons = [it for it in L if it in sl]
    k = len(ons)
    wr = L.index(ci) if ci in L else -1            # overall rank of winner among valid past clicks
    wo = ons.index(ci) if ci in ons else -1        # rank among on-slate past clicks
    recs.append((u, k, len(L), wr, wo, ref in sl, ci == ref))
A = pd.DataFrame(recs, columns=['u', 'k', 'nvalid', 'wr', 'wo', 'ref_on', 'hit'])
A['kc'] = A.k.clip(upper=4)
print('\nA. by k = # of the user\'s valid past clicks on the realised slate (all half-%d warm clicked rows)' % HALF)
g = A.groupby('kc')
T = pd.DataFrame({'share%': g.size() / len(A) * 100, 'ref_on%': g.ref_on.mean() * 100, 'ref_hit%': g.hit.mean() * 100,
                  'win_is_pastclick_on%': g.wo.apply(lambda s: (s >= 0).mean() * 100),
                  'win=onslate#1%': g.wo.apply(lambda s: (s == 0).mean() * 100),
                  'win=onslate#2%': g.wo.apply(lambda s: (s == 1).mean() * 100),
                  'win=onslate#3%': g.wo.apply(lambda s: (s == 2).mean() * 100),
                  'uniform_onslate%': g.apply(lambda d: ((d.wo >= 0) / d.k.clip(lower=1)).mean() * 100)})
print(T.round(2).to_string())
# among rows where ref is on slate and k>=2: is ref the winner more often than on-slate #2?
for kk in [2, 3, 4]:
    s = A[(A.kc == kk) & A.ref_on]
    print(f' k={kk} ref on slate: n={len(s)} ref wins {s.hit.mean()*100:.2f}%  (rank1 overall = onslate#1 here)')

# ---------------------------------------------------------------- B. candidates, all half-0 rows and k>=3 rows
cands = {'rank#2 of m152': rankk(1), 'rank#3 of m152': rankk(2), 'mostclicked': mostclicked,
         'most recent click': recent, 'r3 rule m0.1 everywhere': r3rule,
         'm0.3': lambda h, ts, v: ranked(h, ts, 0.3)[0] if ranked(h, ts, 0.3) else None,
         'm0.0 (c only, decay)': lambda h, ts, v: ranked(h, ts, 0.0)[0] if ranked(h, ts, 0.0) else None}
PK = {n: sw.picks(f, W) for n, f in cands.items()}
cols = ['rows', 'differ', 'onslate', 'LB', 'LB_ref', 'dLB', 'seLB', 'z', 'h2h_n', 'h2h_d', 'se_h2h']
print('\nB1. all half rows, vs #152 rule')
print(pd.DataFrame({n: sw.compare(W, p) for n, p in PK.items()}).T[cols].round(3).to_string())
m3 = (A.k >= 3).to_numpy()
W3 = W[m3].reset_index(drop=True)
print('\nB2. crowded rows only (k>=3, uses the realised slate to SELECT rows; descriptive), vs #152 rule')
print(pd.DataFrame({n: sw.compare(W3, list(np.array(p, object)[m3])) for n, p in PK.items()}).T[cols].round(3).to_string())

# ---------------------------------------------------------------- C. round-4-like rows (rival-field simulation by selection)
# Round-4 field assumption: rivals re-offer mostclicked, the r3 rule (m0.1) and most-recent click. Round-4-like rows =
# round-2 rows where ALL these rival picks are already on the realised slate (so the round-4 slate ~ this slate).
riv = [sw.picks(f, W) for f in (mostclicked, r3rule, recent)]
full = np.array([all(p[i] in W.slate[i] for p in riv) for i in range(len(W))])
WF = W[full].reset_index(drop=True)
print(f'\nC. round-4-like rows (mostclicked, r3 rule, most-recent all on slate): {full.sum()} rows = {full.mean()*100:.1f}%')
print(pd.DataFrame({n: sw.compare(WF, list(np.array(p, object)[full])) for n, p in PK.items()}).T[cols].round(3).to_string())
nd = np.array([len({p[i] for p in riv}) for i in range(len(W))])
print(' distinct rival picks per row (all rows): ', pd.Series(nd).value_counts(normalize=True).sort_index().round(3).to_dict())
print(' ref hit on round-4-like rows %.2f vs all rows %.2f' % ((WF.ref == WF.ci).mean() * 100, (W.ref == W.ci).mean() * 100))
print('DONE')
