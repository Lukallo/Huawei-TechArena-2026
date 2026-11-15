import pandas as pd, numpy as np
pd.set_option('display.width',200)
df=pd.read_parquet('fb.parquet')
t0=df.timestamp.min()
ev=df.groupby('e').agg(u=('u','first'),t=('timestamp','first'),c=('clicked','sum'),n=('clicked','size')).reset_index().sort_values(['u','t','e'])
ev['k']=ev.groupby('u').cumcount()
ev['pc']=ev.groupby('u').c.cumsum()-ev.c
ev['hr']=(ev.t-t0)//3600
ev['ut0']=ev.groupby('u').t.transform('min'); ev['el']=(ev.t-ev.ut0)/3600
print('first event time', ev.drop_duplicates('u').t.sub(t0).describe())
# k vs hour
ev['kb']=pd.cut(ev.k,[-1,0,1,2,4,9,19,39,69,100])
# slate size
print(ev.groupby('n').c.agg(['mean','size']))
# gap
ev['gap']=ev.groupby('u').t.diff()
l=ev[ev.k>=20]; print(l.groupby(pd.qcut(l.gap,10)).c.mean())
# prev event clicked
ev['prevc']=ev.groupby('u').c.shift()
l=ev[ev.k>=20]; print(l.groupby('prevc').c.agg(['mean','size']))
# shows of item to user: re-show stats
df=df.merge(ev[['e','k']],on='e').sort_values(['u','timestamp','e'])
df['seen']=df.groupby(['u','it']).cumcount()
df['pclk']=df.groupby(['u','it']).clicked.cumsum()-df.clicked
late=df[df.k>=10]
print(late.groupby(['seen',late.pclk.clip(upper=2)]).clicked.agg(['mean','size','sum']))
cat=pd.read_parquet('C:/ta/data/r3in/catalog.parquet')
its=pd.read_parquet('C:/ta/data/r3in/feedback_long.part1of4.parquet').itemID.unique()
print('in cat', np.isin(its,cat.itemID).mean(), cat.valid_from.value_counts().head(5), cat.valid_to.value_counts().head(5))
# item overdispersion in late phase
g=late.groupby('it').clicked.agg(['sum','size']); p=g['sum'].sum()/g['size'].sum()
chi=((g['sum']-g['size']*p)**2/(g['size']*p*(1-p))).mean(); print('item chi2/df late',chi, len(g))
e=df[df.k<3]; g=e.groupby('it').clicked.agg(['sum','size']); p=g['sum'].sum()/g['size'].sum()
print('item chi2/df early',((g['sum']-g['size']*p)**2/(g['size']*p*(1-p))).mean())
# item first seen
f=df.groupby('it').timestamp.min(); print(((f-t0)//3600).value_counts().sort_index().head(10)); print(((f-t0)//86400).value_counts())
