import pandas as pd, numpy as np
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
c=pd.read_csv(D+'catalog.csv'); x=pd.read_csv(D+'x_pred.csv'); f=pd.read_parquet(D+'feedback_long.parquet')
print('feedback ts', pd.to_datetime(f.timestamp.min(),unit='s'), pd.to_datetime(f.timestamp.max(),unit='s'))
print('x ts', pd.to_datetime(x.timestamp.min(),unit='s'), pd.to_datetime(x.timestamp.max(),unit='s'))
shown=set(f.itemID); cat=set(c.itemID)
print('catalog',len(cat),'shown',len(shown),'shown&cat',len(shown&cat),'cat not shown',len(cat-shown))
c['dur_h']=(c.valid_to-c.valid_from)/3600
print(c.dur_h.describe())
print('full-window items', ((c.valid_from==1736380800)&(c.valid_to==1736812800)).sum())
c['shown']=c.itemID.isin(shown)
print(c.groupby('shown').dur_h.describe())
# valid items per x_pred time (sample)
xs=x.timestamp.values[::500]
vf=c.valid_from.values; vt=c.valid_to.values; sh=c.shown.values
nv=[((vf<=t)&(t<vt)).sum() for t in xs]; nvs=[((vf<=t)&(t<vt)&sh).sum() for t in xs]
print('valid per row: mean',np.mean(nv),'min',np.min(nv),'shown-valid mean',np.mean(nvs),'min',np.min(nvs))
# item stats
g=f.groupby('itemID').agg(imp=('clicked','size'),clk=('clicked','sum'))
print(g.describe())
ev=f.groupby('event_id').clicked.sum(); print('clicked slates', (ev>0).mean(), 'multi-click', (ev>1).sum())
# feedback per day
f['day']=pd.to_datetime(f.timestamp,unit='s').dt.day
print(f.groupby('day').agg(n=('clicked','size'),c=('clicked','mean')))
# item first/last shown time
fs=f.groupby('itemID').timestamp.agg(['min','max'])
print('item shown span h', ((fs['max']-fs['min'])/3600).describe())
