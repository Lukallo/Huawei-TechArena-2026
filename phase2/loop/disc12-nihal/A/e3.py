import pandas as pd,numpy as np
pd.set_option('display.width',250)
d='C:/Users/reddy/OneDrive/Desktop/Huawei/phase-2-round-3-input/'
f=pd.read_parquet('feat.parquet'); t0=f.timestamp.min()
f['h']=(f.timestamp-t0)/3600; f['day']=(f.h//24).astype(int)
im=pd.read_parquet('imap.parquet').set_index('i').itemID; um=pd.read_parquet('umap.parquet').set_index('u').user_id
cat=pd.read_parquet(d+'catalog.parquet'); cat['ci']=np.arange(len(cat))
# item first/last seen
g=f.groupby('i').timestamp.agg(['min','max','size']); g['h0']=(g['min']-t0)/3600; g['h1']=(g['max']-t0)/3600
print('item first-seen hour dist');print(g.h0.describe(percentiles=[.5,.8,.9,.95,.99]));print('last-seen');print(g.h1.describe(percentiles=[.01,.05,.1,.2,.5]))
f['age']=(f.timestamp-f.i.map(g['min']))/3600; f['ttl']=(f.i.map(g['max'])-f.timestamp)/3600
late=f[(f.uidx>=25)&(f.pcn==0)]
print('late fresh CTR by item age (items first seen after h>1)')
l2=late[late.i.map(g.h0)>1]
print(l2.groupby(pd.cut(l2.age,[0,1,3,6,12,24,48,72],right=False),observed=True).clicked.agg(['mean','size']).T)
print('late fresh CTR, always-on items', late[late.i.map(g.h0)<=1].clicked.mean())
# catalogue validity of items vs CTR
itc=late.groupby('i').clicked.agg(['sum','size']); itc['item']=im.reindex(itc.index).values
itc=itc.merge(cat,left_on='item',right_on='itemID',how='left')
itc['incat']=itc.ci.notna(); print(itc.groupby('incat')[['sum','size']].sum().assign(ctr=lambda x:x['sum']/x['size']))
itc['vf_late']=itc.valid_from>1736380800; itc['vt_early']=itc.valid_to<1736812800
print(itc.groupby(['vf_late','vt_early'])[['sum','size']].sum().assign(ctr=lambda x:x['sum']/x['size']))
itc['cib']=pd.cut(itc.ci,10); print(itc.groupby('cib',observed=True)[['sum','size']].sum().assign(ctr=lambda x:x['sum']/x['size']).T)
# item CTR reliability: day1 vs day2 late-fresh CTR correlation & early(uidx<10) vs late
a=f[(f.pcn==0)]
e=a[a.uidx<10].groupby('i').clicked.agg(['sum','size']); d1=a[(a.day==1)].groupby('i').clicked.agg(['sum','size']); d2=a[a.day==2].groupby('i').clicked.agg(['sum','size'])
x=pd.concat([e.add_prefix('e_'),d1.add_prefix('d1_'),d2.add_prefix('d2_')],axis=1).dropna(); x=x[(x.d1_size>300)&(x.d2_size>300)&(x.e_size>100)]
for p in 'e d1 d2'.split(): x[p]=x[p+'_sum']/x[p+'_size']
print('n items',len(x)); print(x[['e','d1','d2']].corr(method='spearman'))
print('sd of d2 ctr',x.d2.std(),'binomial sd expected',np.sqrt((x.d2.mean()*(1-x.d2.mean())/x.d2_size).mean()), 'mean',x.d2.mean())
# top decile by d1 -> d2 ctr ; by e -> d2
for p in ['e','d1']:
    q=pd.qcut(x[p].rank(method='first'),10,labels=False); print(p,'decile -> d2 ctr',(x.groupby(q).d2_sum.sum()/x.groupby(q).d2_size.sum()).round(4).tolist())
# ID structure
uu=um.reindex(a.u).str[4].values; ii=im.reindex(a.i).str[4].values
a2=a.assign(same=(uu==ii)); print('same first hex',a2.groupby('same').clicked.agg(['mean','size']))
