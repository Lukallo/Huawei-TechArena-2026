import pandas as pd,numpy as np
d='C:/Users/reddy/OneDrive/Desktop/Huawei/phase-2-round-3-input/'
f=pd.read_parquet(d+'feedback_long.parquet')
f['row']=np.arange(len(f))
f['pos']=f.groupby('event_id').cumcount()
f['n']=f.groupby('event_id').pos.transform('size')
print(f.n.value_counts())
print(f.groupby('pos').clicked.agg(['mean','size']))
ev=f.groupby('event_id',sort=False).agg(u=('user_id','first'),t=('timestamp','first'),c=('clicked','sum'),r=('row','first'))
print(ev.c.value_counts())
print('file order sorted by t?',ev.t.is_monotonic_increasing, ev.head(10))
ev['day']=(ev.t-ev.t.min())//86400
print(ev.groupby('day').c.agg(['mean','size']))
# pos by day
f['day']=(f.timestamp-f.timestamp.min())//86400
print(f.pivot_table(index='day',columns='pos',values='clicked',aggfunc='mean'))
# same-ts events per user
print('dup (u,t):',ev.duplicated(['u','t']).mean())
ev=ev.sort_values(['u','t']); ev['gap']=ev.groupby('u').t.diff()
print(ev.gap.describe(percentiles=[.01,.05,.1,.25,.5,.75,.9,.99]))
print(ev.groupby('u').size().describe())
# item id lexical / event id structure
it=f.groupby('itemID').clicked.agg(['mean','size','sum'])
print(it.describe()); print(it.sort_values('sum').tail(8))
c=pd.read_parquet(d+'catalog.parquet'); print(it.index.isin(c.itemID).mean(), c.itemID.isin(it.index).mean())
print(ev.r.head())
