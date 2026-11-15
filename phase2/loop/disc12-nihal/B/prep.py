import pandas as pd, numpy as np
R='C:/Users/reddy/OneDrive/Desktop/Huawei/work/disc12/shared/venue_data/round-2/'
I=R+'phase-2-round-2-input/'
fb=pd.read_parquet(I+'feedback_long.parquet'); x=pd.read_parquet(I+'x_pred.parquet'); cat=pd.read_parquet(I+'catalog.parquet')
print(fb.dtypes, fb.head(), x.head(), cat.head(), len(cat))
L=pd.read_csv(R+'phase-2-round-2-labels.csv.gz'); print(L.dtypes, L.head(8), len(L))
L.to_parquet('labels2.parquet')
G0=1736380800
fb['game']=fb.timestamp>=G0
for nm,d in [('log',fb[~fb.game]),('game1',fb[fb.game]),('lab2',L)]:
    ev=d.groupby('event_id').agg(n=('itemID','size'),c=('clicked','sum'),u=('user_id','first'),t=('timestamp','first'))
    print(nm,len(ev),'users',ev.u.nunique(),'t',pd.to_datetime(ev.t.min(),unit='s'),pd.to_datetime(ev.t.max(),unit='s'))
    print(' size dist',ev.n.value_counts(normalize=True).sort_index().round(3).to_dict())
    print(' click rate',ev.c.mean().round(4),'by size',ev.groupby('n').c.mean().round(3).to_dict())
    print(' events/user',ev.groupby('u').size().describe().round(1).to_dict())
print('x',len(x),x.user_id.nunique(),pd.to_datetime(x.timestamp.min(),unit='s'),pd.to_datetime(x.timestamp.max(),unit='s'))
print(x.columns.tolist(), L.columns.tolist())
gu=set(fb[fb.game].user_id); print('x users with game hist',x.user_id.isin(gu).mean())
