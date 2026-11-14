import pandas as pd, numpy as np, json
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
ev=pd.DataFrame([json.loads(l) for l in open(D+'feedback.jsonl')])
ev['clk']=ev.clicked_item.notna().astype(int); ev['n']=ev.displayed_items.str.len()
ev=ev.sort_values(['timestamp','event_id']).reset_index(drop=True)
t0=ev.timestamp.min()
ev['rk']=ev.groupby('user_id').cumcount(); ev['day']=(ev.timestamp-t0)//86400
ev['pc']=ev.groupby('user_id').clk.cumsum()-ev.clk
ev['gap']=ev.groupby('user_id').timestamp.diff()
f=ev.groupby('user_id').timestamp.min(); print('user first event (h) quantiles',((f-t0)/3600).quantile([0,.1,.5,.9,.99,1]).round(1).values)
print('events/user/day'); print(ev.groupby(['user_id','day']).size().unstack(fill_value=0).describe().round(2))
print('click rate rk-bin x day'); ev['rkb']=pd.cut(ev.rk,[-1,1,3,5,7,9,11,13,15,17,19])
print(ev.pivot_table(index='rkb',columns='day',values='clk',aggfunc='mean').round(3)); print(ev.pivot_table(index='rkb',columns='day',values='clk',aggfunc='size'))
ev['hb']=((ev.timestamp-t0)//(6*3600))
print('click rate by 6h block'); print(ev.groupby('hb').clk.mean().round(3).values)
print('rate by prior clicks at fixed rk 8-11, day1'); s=ev[(ev.rk.between(8,11))]
print(s.pivot_table(index='pc',columns='day',values='clk',aggfunc=['mean','size']).round(3))
print('rate by gap decile'); ev['gb']=pd.qcut(ev.gap,10); print(ev.groupby('gb').clk.mean().round(3).values)
# item age / exposure effect
L=pd.read_parquet(D+'feedback_long.parquet').merge(ev[['event_id','rk','day','clk','n']],on='event_id')
L=L.sort_values(['timestamp','event_id']); L['iexp']=L.groupby('itemID').cumcount(); L['ifirst']=L.groupby('itemID').timestamp.transform('min'); L['iage']=(L.timestamp-L.ifirst)/3600
L['icl']=L.groupby('itemID').clicked.cumsum()-L.clicked
print('item click rate by item exposure bin x day'); L['ieb']=pd.cut(L.iexp,[-1,2,5,10,20,40,80,200])
print(L.pivot_table(index='ieb',columns='day',values='clicked',aggfunc='mean').round(4))
# items first seen late vs early at same day
L['late']=(L.ifirst-t0)>86400
print(L.groupby(['day','late']).clicked.agg(['mean','size']).round(4))
# logistic regression event-level
import statsmodels.api as sm
X=pd.DataFrame({'rk':ev.rk,'lrk':np.log1p(ev.rk),'t':(ev.timestamp-t0)/86400,'lt':np.log1p((ev.timestamp-t0)/3600),'pc':ev.pc,'c':1.0})
for cols in [['c','lrk'],['c','lt'],['c','lrk','lt'],['c','lrk','lt','rk','t','pc']]:
    m=sm.Logit(ev.clk,X[cols]).fit(disp=0); print(cols, 'll',round(m.llf,1), m.params.round(3).to_dict(), m.tvalues.round(1).to_dict())
