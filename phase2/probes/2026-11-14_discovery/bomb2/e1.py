import pandas as pd, numpy as np
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
f=pd.read_parquet(D+'feedback_long.parquet'); x=pd.read_parquet(D+'x_pred.parquet'); c=pd.read_parquet(D+'catalog.parquet')
print(f.dtypes, f.shape); 
f['pos']=f.groupby('event_id').cumcount()
print('ts range fb', f.timestamp.min(), f.timestamp.max(), pd.to_datetime(f.timestamp.min(),unit='s'), pd.to_datetime(f.timestamp.max(),unit='s'))
print('x ts', pd.to_datetime(x.timestamp.min(),unit='s'), pd.to_datetime(x.timestamp.max(),unit='s'))
print('pos CTR', f.groupby('pos').clicked.agg(['mean','size']))
ev=f.groupby('event_id').agg(n=('itemID','size'),c=('clicked','sum'),t=('timestamp','first'),u=('user_id','first'))
print(ev.groupby('n').c.agg(['mean','size']))
print('clicks per event dist', ev.c.value_counts())
# catalog
W0,W1=1736380800,1736812800
c['dur']=(c.valid_to-c.valid_from)/3600
print(c.describe())
print('full-window items', ((c.valid_from<=W0)&(c.valid_to>=W1)).sum(), 'from>W0', (c.valid_from>W0).sum(), 'to<W1',(c.valid_to<W1).sum())
print('from<W0', (c.valid_from<W0).sum(), 'to>W1',(c.valid_to>W1).sum())
shown=set(f.itemID); cat=set(c.itemID)
print('shown',len(shown),'cat',len(cat),'both',len(shown&cat),'cat not shown',len(cat-shown),'shown not cat',len(shown-cat))
c['shown']=c.itemID.isin(shown)
print(c.groupby('shown').agg(n=('dur','size'),dur=('dur','median'),vf=('valid_from','median'),vt=('valid_to','median'), full=('dur',lambda s:(s>=119.9).mean())))
print(c.dur.round().value_counts().head(15))
# item stats
it=f.groupby('itemID').agg(imp=('clicked','size'),clk=('clicked','sum'),t0=('timestamp','min'),t1=('timestamp','max'))
it['ctr']=it.clk/it.imp
print(it.describe())
it=it.join(c.set_index('itemID'),how='left')
print('items shown, in catalogue:', it.valid_from.notna().sum())
print(it.sort_values('clk',ascending=False).head(15))
# number valid at time
ts=np.linspace(W0,W1-1,11)
for t in ts: 
    v=(c.valid_from<=t)&(c.valid_to>t); print(pd.to_datetime(t,unit='s'), v.sum(), (v&c.shown).sum())
# x_pred structure
g=x.groupby('user_id').timestamp
print('rows/user', g.size().describe())
d=x.sort_values(['user_id','timestamp']).groupby('user_id').timestamp.diff().dropna()
print('gap h', (d/3600).describe())
fu=set(f.user_id); print('x users in fb', x.user_id.isin(fu).mean(), x.user_id.nunique())
# feedback item exposure windows: is exposure of item limited in time?
it['span_h']=(it.t1-it.t0)/3600
print(it.span_h.describe())
