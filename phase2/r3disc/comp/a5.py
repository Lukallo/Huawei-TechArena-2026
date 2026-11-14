import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',100)
P=pd.read_parquet('past2.parquet')
P=P[P.left>0]
# per user-item: fraction of the user's rows (where item valid) with item on slate
g=P[P.ours==0].groupby(['uid','item']).agg(n=('on','size'),f=('on','mean'),crank=('crank','first'),npc=('npc','max'),c=('c','first'))
g=g[g.n>=10]
print('user-item on-slate fraction distribution (n>=10 rows, not ours):')
print(pd.crosstab(g.crank.clip(upper=5),pd.cut(g.f,[-.01,0,.1,.3,.7,.9,.999,1])))
# index of row within user (order) vs on-slate for partial items
P['k']=P.groupby(['uid','item']).t.rank(method='first')
part=P.merge(g[(g.f>0)&(g.f<1)].reset_index()[['uid','item']],on=['uid','item'])
print('partial items: on rate by row index within user:',part.groupby('k').on.mean().round(3).tolist())
print('partial items: on rate by day:',part.groupby(((part.t-1736812800)//86400)).on.mean().round(3).tolist())
print('all non-P1 past: on rate by day:',P[P.crank>1].groupby(((P.t-1736812800)//86400)).on.mean().round(3).tolist())
# runs: transitions per user-item sequence
part=part.sort_values(['uid','item','t']); part['chg']=(part.on!=part.groupby(['uid','item']).on.shift()).astype(int)
tr=part.groupby(['uid','item']).chg.sum()-1
print('transitions per partial user-item:',tr.value_counts().sort_index().head(10).to_dict())
# number of distinct past-click items on slate per row vs npc
R=P.groupby('row').agg(npc=('npc','first'),non=('on','sum'))
print(pd.crosstab(R.npc.clip(upper=8),R.non.clip(upper=6),normalize='index').round(3))
