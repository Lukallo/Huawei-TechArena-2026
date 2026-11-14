import pandas as pd, numpy as np
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
f=pd.read_parquet(D+'feedback_long.parquet'); c=pd.read_parquet(D+'catalog.parquet'); x=pd.read_parquet(D+'x_pred.parquet')
T0=1736121600
ev=f.groupby('event_id').agg(u=('user_id','first'),c=('clicked','max'),t=('timestamp','first')).sort_values(['u','t'])
ev['i']=ev.groupby('u').cumcount(); ev['day']=(ev.t-T0)//86400
print('first-event time per user (h):', ((ev[ev.i==0].t-T0)/3600).describe())
print('last-event time per user (h):', ((ev[ev.i==19].t-T0)/3600).describe())
print(ev.pivot_table(index=pd.cut(ev.i,[-1,1,3,6,10,14,19]),columns='day',values='c',aggfunc='mean').round(3))
print(ev.pivot_table(index=pd.cut(ev.i,[-1,1,3,6,10,14,19]),columns='day',values='c',aggfunc='size'))
# prior clicks count by user as covariate
ev['pcl']=ev.groupby('u').c.cumsum()-ev.c
print('by prior clicks x index'); print(ev.pivot_table(index=pd.cut(ev.i,[-1,1,3,6,10,14,19]),columns=ev.pcl.clip(0,6),values='c',aggfunc='mean').round(3))
# item age
f=f.join(ev[['i','day']],on='event_id')
it=f.groupby('itemID').timestamp.agg(t0='min',n='size')
f=f.join(it,on='itemID'); f['age_h']=(f.timestamp-f.t0)/3600; f['late']=f.t0>T0+12*3600
print('items by first-shown hour bucket'); print(pd.cut((it.t0-T0)/3600,[-1,1,3,6,12,24,48,72]).value_counts().sort_index())
print('CTR by item entry (late=first shown >12h) x day'); print(f.pivot_table(index='late',columns='day',values='clicked',aggfunc=['mean','size']).round(4))
late=f[f.late]; print('late items: CTR by age_h'); print(late.groupby(pd.cut(late.age_h,[-.1,1,6,24,48,72])).clicked.agg(['mean','size']))
# gaps: x_pred vs feedback
print('fb gap between user events h', (ev.groupby('u').t.diff()/3600).describe())
# time-of-day within day at fixed index? index by hour-of-day pattern
print('CTR by day x 6h block', ev.groupby([(ev.t-T0)//21600]).c.agg(['mean','size']).round(3))
print('mean user index by 6h block', ev.groupby([(ev.t-T0)//21600]).i.mean().round(1).tolist())
