import pandas as pd, numpy as np, glob
fs=sorted(glob.glob('C:/ta/data/r3in/feedback_long.part*of4.parquet'))
df=pd.concat([pd.read_parquet(f) for f in fs],ignore_index=True)
print(df.shape, df.dtypes)
print(df.head(12))
t0=df.timestamp.min(); df['day']=(df.timestamp-t0)//86400
print(df.groupby('day').agg(n=('clicked','size'),c=('clicked','mean'),ev=('event_id','nunique'),u=('user_id','nunique')))
ev=df.groupby('event_id').agg(n=('clicked','size'),c=('clicked','sum'),nu=('user_id','nunique'),nt=('timestamp','nunique'))
print(ev.n.value_counts().sort_index()); print(ev.c.value_counts()); print(ev.nu.max(), ev.nt.max())
print('items',df.itemID.nunique())
ue=df.groupby('user_id').event_id.nunique(); print(ue.describe())
uc=df.groupby('user_id').clicked.sum(); print(uc.describe()); print((uc==0).mean())
# is event order contiguous in file? position
df['pos']=df.groupby('event_id').cumcount()
print(df.groupby('pos').clicked.agg(['mean','size']))
# within-event item id sorted?
g=df.groupby('event_id').itemID
print('sorted frac', (df.itemID.diff().where(df.pos>0)>0).mean(), (df.pos>0).mean())
ic=df.groupby('itemID').clicked.agg(['mean','size']); print(ic.describe()); print(ic.sort_values('size').tail(10))
cat=pd.read_parquet('C:/ta/data/r3in/catalog.parquet'); print(cat.shape); print(cat.head()); print(cat.describe())
xp=pd.read_parquet('C:/ta/data/r3in/x_pred.parquet'); print(xp.shape, xp.user_id.nunique(), xp.user_id.isin(df.user_id).mean())
print(df.timestamp.min(), df.timestamp.max())
# per-user timestamps: events per user-timestamp
print(df.groupby(['user_id','timestamp']).event_id.nunique().value_counts().head())
