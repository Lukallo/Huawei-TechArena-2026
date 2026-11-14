import pandas as pd, numpy as np
W='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_fable'
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
m=pd.read_pickle(f'{W}/m.pkl'); fb=pd.read_pickle(f'{W}/fb.pkl'); cat=pd.read_csv(f'{D}/r2in/catalog.csv').set_index('itemID')
R1=1736380800; T0=1736812800
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
first=fb.groupby('user_id').timestamp.min()
r1=fb[fb.timestamp>=R1]; r1cold=r1[r1.user_id.map(first)>=R1]
print('r1 events',len(r1),'r1 cold-user events',len(r1cold),'users',r1cold.user_id.nunique())
def tab(df):
    sh=df.displayed_items.explode().value_counts(); ck=df.clicked_item.value_counts()
    return pd.DataFrame({'clk':ck,'shows':sh}).fillna(0).assign(ctr=lambda d:d.clk/d.shows)
ta=tab(fb); tr=tab(r1); tc=tab(r1cold); tc_late=tab(r1cold[r1cold.timestamp>=T0-2*86400])
rank={
 'a_most_clicks_all_feedback': ta.clk,
 'b_most_clicks_prev_round': tr.clk,
 'c_most_clicks_prev_round_cold_users': tc.clk,
 'd_ctr_all(min200shows)': ta.ctr[ta.shows>=200],
 'e_ctr_prev_round_cold(min200)': tc.ctr[tc.shows>=200],
 'f_most_clicks_cold_last2days': tc_late.clk,
}
g=m[(m.seg=='cold')&m.clicked.notna()].copy()
rng=np.random.default_rng(0)
def boot(df,col,B=500):
    x=df.groupby('user_id')[col].agg(['sum','size']); s=x['sum'].values; n=x['size'].values
    idx=rng.integers(0,len(x),(B,len(x)))
    return 100*s.sum()/n.sum(), (100*s[idx].sum(1)/n[idx].sum(1)).std()
g['ours']=g.hit.astype(float)
print('cold ours: sel %.2f ±%.2f conf %.2f ±%.2f'%(*boot(g[g.day<=3],'ours'),*boot(g[g.day>=4],'ours')))
for name,sc in rank.items():
    order=[i for i in sc.sort_values(ascending=False).index if i in vf]
    def pick(t):
        for i in order:
            if vf[i]<=t<=vt[i]: return i
    it=np.array([pick(t) for t in g.timestamp],dtype=object)
    on=np.array([i in s for i,s in zip(it,g.slate)]); g['x']=((g.clicked.values==it)&on).astype(float)
    print('%-38s picks %s on-slate %5.1f%% | sel d1-3 %.2f ±%.2f | conf d4-5 %.2f ±%.2f | all %.2f ±%.2f'%(name,[(i[-8:],int(n)) for i,n in pd.Series(it).value_counts().items()],100*on.mean(),*boot(g[g.day<=3],'x'),*boot(g[g.day>=4],'x'),*boot(g,'x')), '| top3 order',[i[-8:] for i in order[:3]])
print(ta.sort_values('clk',ascending=False).head(4).assign(vto=lambda d:[(vt.get(i,0)-T0)/86400 for i in d.index]).rename(index=lambda s:s[-8:]).round(3))
print(tc.sort_values('clk',ascending=False).head(4).rename(index=lambda s:s[-8:]).round(3))
# seen_noclick: was 0778 shown to them historically?
sn=set(m[m.seg=='seen_noclick'].user_id); h=fb[fb.user_id.isin(sn)]
print('seen_noclick hist events',len(h),'top shown',[(i[-8:],n) for i,n in h.displayed_items.explode().value_counts().head(4).items()])
# for R3: cold-user ranking from R2 labels (released before r3)
gc=m[m.seg=='cold']; c2=gc[gc.clicked.notna()]
print('R2 cold: clicks by item (all, last2days)',[(i[-8:],n) for i,n in c2.clicked.value_counts().items()],[(i[-8:],n) for i,n in c2[c2.day>=4].clicked.value_counts().items()])
# position effect? clicked position in slate list
pos=[s.index(c) for s,c in zip(c2.slate,c2.clicked)]; print('cold clicked pos dist',pd.Series(pos).value_counts(normalize=True).sort_index().round(3).values, 'pos of 0778',pd.Series([next((k for k,i in enumerate(s) if i.endswith('0778e6cd')),-1) for s in gc.slate]).value_counts(normalize=True).sort_index().round(3).to_dict())
# score variants for sanity vs leaderboard
c=m[m.clicked.notna()]
print('R2 variants: micro %.2f, per-user mean %.2f, per-day mean %.2f, hits/all rows %.2f'%(100*c.hit.mean(),100*c.groupby('user_id').hit.mean().mean(),100*c.groupby('day').hit.mean().mean(),100*c.hit.sum()/len(m)))
