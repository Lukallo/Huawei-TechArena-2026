import pandas as pd, numpy as np
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
f=pd.read_parquet(D+'feedback_long.parquet')
f=f.sort_values(['user_id','timestamp','event_id']).reset_index(drop=True)
# prior exposures of (user,item) strictly before this event
f['k']=f.groupby(['user_id','itemID']).cumcount()
f['pc']=f.groupby(['user_id','itemID']).clicked.cumsum()-f.clicked
print('same item twice in an event:', f.duplicated(['event_id','itemID']).sum())
print('by prior exposures'); print(f.groupby(f.k.clip(0,3)).clicked.agg(['mean','sum','size']))
r=f[f.k>0]
print('repeat imps by prior click'); print(r.groupby(r.pc.clip(0,1)).clicked.agg(['mean','sum','size']))
# control for item quality: expected CTR using leave-one-out item ctr
it=f.groupby('itemID').clicked.agg(['sum','size'])
f=f.join(it,on='itemID'); f['loo']=(f['sum']-f.clicked+0.083*20)/(f['size']-1+20)
for name,m in [('fresh',f.k==0),('seen,noclick',(f.k>0)&(f.pc==0)),('seen,clicked',(f.k>0)&(f.pc>0))]:
    s=f[m]; p=s.clicked.mean(); print(name, len(s), 'obs',round(p,4),'exp(loo item ctr)',round(s.loo.mean(),4),'se',round(np.sqrt(p*(1-p)/len(s)+1e-12),4))
# user-level: gap between repeats
# user click propensity heterogeneity
ev=f.groupby('event_id').agg(u=('user_id','first'),c=('clicked','max'),t=('timestamp','first'))
uc=ev.groupby('u').c.sum(); print('user clicks of 20: var',uc.var(),'binom var',20*.249*.751); print(uc.value_counts().sort_index())
# sequential: P(click | clicked previous event)
ev=ev.sort_values(['u','t']); ev['prev']=ev.groupby('u').c.shift()
print(ev.groupby('prev').c.mean())
ev['i']=ev.groupby('u').cumcount(); print(ev.groupby('i').c.mean().round(3).tolist())
# item drift: day split
f['day']=(f.timestamp-1736121600)//86400
p=f.pivot_table(index='itemID',columns='day',values='clicked',aggfunc=['sum','count']).fillna(0)
m=(p['count']>=8).all(axis=1); q=(p['sum']/p['count'])[m]
print('n items',m.sum()); print(q.corr())
print('imps per day', f.groupby('day').size(), f.groupby('day').clicked.mean())
# hour of day
f['h']=(f.timestamp%86400)//3600; print(f.groupby('h').clicked.mean().round(3).tolist())
