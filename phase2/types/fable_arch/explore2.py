import pandas as pd, numpy as np, glob
pd.set_option('display.width',200)
fs=sorted(glob.glob('C:/ta/data/r3in/feedback_long.part*of4.parquet'))
df=pd.concat([pd.read_parquet(f) for f in fs],ignore_index=True)
t0=df.timestamp.min(); df['day']=(df.timestamp-t0)//86400
df['u']=pd.factorize(df.user_id)[0]; df['it']=pd.factorize(df.itemID)[0]; df['e']=pd.factorize(df.event_id)[0]
df['pos']=df.groupby('e').cumcount()
df.drop(columns=['event_id']).to_parquet('fb.parquet')
print('hour ctr'); df['hr']=(df.timestamp-t0)//3600
print(df.groupby('hr').clicked.agg(['mean','size']).to_string())
ic=df.groupby(['it','day']).clicked.agg(['mean','size','sum']).unstack()
print(ic.describe())
tot=df.groupby('it').clicked.agg(['mean','size','sum']).sort_values('sum')
print(tot.tail(15)); print((tot['sum']==0).mean())
print(np.corrcoef(ic['mean'][0].fillna(0),ic['mean'][2].fillna(0)))
# events per user per day, time gaps
ev=df.drop_duplicates('e').sort_values(['u','timestamp'])
print(ev.groupby(['u','day']).size().describe())
gap=ev.groupby('u').timestamp.diff(); print(gap.describe()); print(gap.quantile([.01,.1,.5,.9,.99]))
# user click by event index
ev['k']=ev.groupby('u').cumcount()
evc=df.groupby('e').clicked.sum(); ev['c']=ev.e.map(evc)
print(ev.groupby(ev.k//5).c.mean().to_string())
cat=pd.read_parquet('C:/ta/data/r3in/catalog.parquet'); print(cat.shape); print(cat.head()); print(cat.describe())
xp=pd.read_parquet('C:/ta/data/r3in/x_pred.parquet'); print(xp.shape, xp.user_id.nunique(), xp.user_id.isin(df.user_id).mean())
# distinct items per user; repeats
print(df.groupby('u').it.nunique().describe())
# item sorted within event?
a=df.itemID.values; p=df.pos.values
print('asc frac', np.mean(a[1:][p[1:]>0]>a[:-1][p[1:]>0]))
