# Segment S = warm rows where the r3 pick has 0 < f_pool <= 0.5. Descriptives + honest yardsticks + switch rules.
import sys, numpy as np, pandas as pd
L = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r1/lever/'
B = 300
def boot(U, x, seed=0):
    rng = np.random.default_rng(seed); g = pd.DataFrame(dict(u=U, x=x.astype(float))).groupby('u').x.agg(['sum', 'size']).values
    return np.std([(lambda s: s[0] / s[1])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]) * 100
def mean_se(U, x): return f'{x.mean()*100:5.1f} ({boot(U, x):.1f}) n={len(x)}'

def load(Td):
    D = pd.read_pickle(L + f'cand_T{Td}.pkl'); t, d = D['t'], D['d']
    d = d.drop_duplicates(['rowid', 'item'])
    fp = d.set_index(['rowid', 'item']).f_pool
    t['f3'] = [fp.get((a, b), np.nan) for a, b in zip(t.rowid, t.r3)]
    return t, d

def alt_table(t, d, thr=0.7):
    """per row: best high-f valid past click other than r3 (max f, then nclk, then dsum)"""
    c = d[(d.nclk > 0) & (d.f_pool > thr)].merge(t[['rowid', 'r3']], on='rowid')
    c = c[c.item != c.r3].sort_values(['rowid', 'nclk', 'f_pool', 'dsum'], ascending=[True, False, False, False])
    return c.groupby('rowid').first()[['item', 'nclk', 'f_pool', 'p']]

def main():
  for Td in [float(a) for a in sys.argv[1:]]:
    t, d = load(Td)
    nk = d.set_index(['rowid', 'item']).nclk; pp = d.set_index(['rowid', 'item']).p
    t['n3'] = [nk.get((a, b), 0) for a, b in zip(t.rowid, t.r3)]
    S = t[(t.f3 > 0) & (t.f3 <= 0.5)].copy()
    print(f'=== T={Td}: warm {len(t)}, S {len(S)} ({len(S)/len(t)*100:.1f}%)')
    U = S.u.values
    on = np.array([a in s for a, s in zip(S.r3, S.slate)]); won = (S.r3 == S.click).values
    forced = (S.our_r1 == S.r3).values
    print(f' r3 pick on-slate {on.mean()*100:.1f}%  LB {mean_se(U, won)}  our r1 offer == pick {forced.mean()*100:.1f}%')
    print(f' r3 win | on slate: {mean_se(U[on], won[on])};  | on slate via rivals only: {mean_se(U[on & ~forced], won[on & ~forced])};  | our r1 offered it: {mean_se(U[forced], won[forced])}')
    A = alt_table(t, d); S = S.join(A.add_prefix('a_'), on='rowid')
    has = S.a_item.notna().values
    print(f' rows with a high-f (>0.7) alt past click: {has.mean()*100:.1f}%  (n={has.sum()})')
    Sa = S[has]; Ua = Sa.u.values
    fon = np.array([a in s for a, s in zip(Sa.r3, Sa.slate)]); aon = np.array([a in s for a, s in zip(Sa.a_item, Sa.slate)])
    fw = (Sa.r3 == Sa.click).values; aw = (Sa.a_item == Sa.click).values
    print(f'  alt on-slate {aon.mean()*100:.1f}%, fav on-slate {fon.mean()*100:.1f}%; nclk lead fav-alt: ' +
          str((Sa.n3 - Sa.a_nclk).value_counts().sort_index().head(8).to_dict()))
    print(f'  LB fav {mean_se(Ua, fw)} | LB alt {mean_se(Ua, aw)} | dLB(alt-fav) {(aw.mean()-fw.mean())*100:+.1f} ({boot(Ua, aw.astype(float)-fw):.1f})')
    b = fon & aon
    print(f'  h2h both on slate n={b.sum()}: fav {fw[b].mean()*100:.1f} alt {aw[b].mean()*100:.1f} d(alt-fav) {(aw[b].mean()-fw[b].mean())*100:+.1f} ({boot(Ua[b], aw[b].astype(float)-fw[b]):.1f})')
    # counterfactual-slate yardstick: keep = fav win | fav on slate (alt is there anyway, rivals offer it);
    # switch = alt win | alt on slate & fav absent (rivals rarely offer fav, so if we switch it is usually gone)
    k = fon; s_ = aon & ~fon
    print(f'  CF keep: fav win | fav on {mean_se(Ua[k], fw[k])} ; CF switch: alt win | alt on & fav off {mean_se(Ua[s_], aw[s_])}')
    for lead in [0, 1, 2]:
        g = (Sa.n3 - Sa.a_nclk).values <= lead
        kk = k & g; ss = s_ & g
        print(f'   lead<={lead} (rows {g.sum()}): keep {mean_se(Ua[kk], fw[kk])} | switch {mean_se(Ua[ss], aw[ss])} | h2h n={(b&g).sum()} d {(aw[b&g].mean()-fw[b&g].mean())*100 if (b&g).sum() else 0:+.1f}')
    pd.to_pickle(S, L + f'S_T{Td}.pkl')

if __name__ == '__main__': main()
