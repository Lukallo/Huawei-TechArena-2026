import pandas as pd,numpy as np
pd.set_option('display.width',250)
f=pd.read_parquet('feat.parquet'); t0=f.timestamp.min()
f['h']=(f.timestamp-t0)/3600; f['day']=(f.h//24).astype(int)
fresh=f[(f.pcn==0)]
print('fresh CTR by hour bin'); 
hb=pd.cut(fresh.h,[0,1,2,4,8,12,24,36,48,60,72],right=False)
print(fresh.groupby(hb,observed=True).clicked.agg(['mean','size']).T)
print('fresh CTR by uidx bin x hour bin')
ub=pd.cut(fresh.uidx,[0,1,2,3,5,10,20,40,70,100],right=False)
print(fresh.pivot_table(index=ub,columns=hb,values='clicked',aggfunc='mean',observed=True).round(4))
print(fresh.pivot_table(index=ub,columns=hb,values='clicked',aggfunc='size',observed=True))
# by prior never-shown vs shown
print('fresh by psh (day>=1)'); print(fresh[fresh.day>=1].groupby('psh').clicked.agg(['mean','size']).head(5))
print('fresh by ucl day>=1'); print(fresh[fresh.day>=1].groupby(pd.cut(fresh[fresh.day>=1].ucl,[0,1,2,4,6,9,13,100],right=False),observed=True).clicked.agg(['mean','size']))
print('fresh by dt_ucl day>=1');g=fresh[fresh.day>=1]; print(g.groupby(pd.cut(g.dt_ucl/3600,[-1,0,.5,1,3,6,12,24,48,72],right=False),observed=True).clicked.agg(['mean','size']))
print('fresh by dt_ev day>=1'); print(g.groupby(pd.cut(g.dt_ev,[0,60,300,900,1800,3600,7200,1e6],right=False),observed=True).clicked.agg(['mean','size']))
pc=f[f.pcn>0]
print('PAST CLICK reshown n',len(pc),pc.clicked.mean())
print(pc.groupby('day').clicked.agg(['mean','size']))
db=pd.cut(pc.pc_dt/3600,[0,1,3,6,12,24,48,72],right=False)
print(pc.pivot_table(index=db,columns='day',values='clicked',aggfunc=['mean','size'],observed=True).round(3))
print(pc.pivot_table(index=db,columns=hb.cat.categories.__class__ and pd.cut(pc.h,[0,4,12,24,48,72],right=False),values='clicked',aggfunc=['mean','size'],observed=True).round(3))
g=pc[pc.day>=1]
for c,b in [('pc_rank',[1,2,3,5,100]),('pcn',[1,2,9]),('sh_since',[0,1,2,9]),('psh',[0,1,2,100]),('ucl',[1,3,6,10,100]),('ndist',[1,3,6,10,100])]:
    print(c);print(g.groupby(pd.cut(g[c],b,right=False),observed=True).clicked.agg(['mean','size']).T)
