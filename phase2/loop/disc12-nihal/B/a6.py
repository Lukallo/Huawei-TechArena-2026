# a6: wear-out of the MD pick within the round (by day / by user's row index), by MD score, by game clicks; cold rows.
import pandas as pd, numpy as np, sys
sys.argv=['a4','none']
from a4 import *
c=pd.read_parquet('c4_blind.parquet'); V=rules(c)
cc=c.gc+c.lc; num=cc-.1*(c.shows-cc); c['mdsc']=np.where(num>0,num/(1+.1*c.aft),num)
def pol(sc): return c.assign(sc=sc).sort_values('sc').drop_duplicates('event_id',keep='last').set_index('event_id')
md=pol(V['MD m.1 d.1 (team)']); l1b=pol(V['L1B shipped r3c (burnt skip)']).loc[md.index]
x=pd.read_parquet(I+'x_pred.parquet').sort_values(['user_id','timestamp']); x['j']=x.groupby('user_id').cumcount()
j=md[['user_id','timestamp']].merge(x[['user_id','timestamp','j']],on=['user_id','timestamp'],how='left').drop_duplicates(['user_id','timestamp']).j.values
md['j']=j[:len(md)] if len(j)==len(md) else np.nan
w=md.clicked_any>0
for nm,p in (('MD',md),('L1B',l1b)):
    day=((p.timestamp-T2)//86400).astype(int)
    print(nm,'warm rows: LB by day',p[w].groupby(day[w]).won.mean().round(3).to_dict(),' win|on by day',p[w&p.on].groupby(day[w&p.on]).won.mean().round(3).to_dict())
print('MD warm LB by user row index:',md[w].groupby(md.j[w]//3*3).won.agg(['mean','size']).round(3).T.to_string())
print('MD warm by MD score bucket (on-rate, win|on, LB, n):')
b=pd.cut(md.mdsc[w],[-9,0,.5,.8,1,1.5,2,3,5,99])
print(md[w].groupby(b).agg(on=('on','mean'),LB=('won','mean'),n=('won','size')).join(md[w&md.on].groupby(b[md.on[w]]).won.mean().rename('win_on')).round(3).to_string())
print('MD warm by game clicks on the pick:'); print(md[w].groupby(md.gc[w].clip(upper=6)).agg(on=('on','mean'),LB=('won','mean'),n=('won','size')).round(3).T.to_string())
print('MD pick by days since its last click:'); print(md[w].groupby(pd.cut(md.since[w],[0,1,2,3,4,5,6,8,13])).agg(on=('on','mean'),LB=('won','mean'),n=('won','size')).round(3).T.to_string())
cold=~w; print('cold rows',cold.sum(),'cold pick (most game clicks) on-rate %.3f win|on %.3f LB %.3f'%(md.on[cold].mean(),md.won[cold&md.on].mean(),md.won[cold].mean()))
# never-click users: share of x_pred users with zero clicks in history, and their clicked-slate share
