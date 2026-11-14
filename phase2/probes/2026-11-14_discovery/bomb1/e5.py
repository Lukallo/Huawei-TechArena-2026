# Shape: per-impression click rate by (item appeal decile from OTHER users' rank>=8 events) x user rank bin.
import pandas as pd, numpy as np, json
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
ev=pd.DataFrame([json.loads(l) for l in open(D+'feedback.jsonl')]).sort_values(['timestamp','event_id']).reset_index(drop=True)
ev['rk']=ev.groupby('user_id').cumcount(); ev['clk']=ev.clicked_item.apply(lambda c:isinstance(c,str))
rng=np.random.default_rng(1); us=ev.user_id.unique(); ev['f']=ev.user_id.map(dict(zip(us,rng.integers(0,2,len(us)))))
L=ev.explode('displayed_items').rename(columns={'displayed_items':'itemID'}); L['c']=(L.itemID==L.clicked_item).astype(int)
parts=[]
for f in [0,1]:
    g=L[(L.f!=f)&(L.rk>=8)].groupby('itemID').c.agg(['sum','size']); g=g[g['size']>=15]
    s=(g['sum']+0.5)/(g['size']+10); t=L[L.f==f].copy(); t['s']=t.itemID.map(s); parts.append(t.dropna(subset=['s']))
T=pd.concat(parts); T['q']=pd.qcut(T.s,[0,.2,.4,.6,.8,.9,.97,1],labels=False); T['rb']=pd.cut(T.rk,[-1,0,1,3,5,9,13,19])
print('click rate per impression: rows=appeal quantile bin (other users, rank>=8), cols=user rank'); print(T.pivot_table(index='q',columns='rb',values='c',aggfunc='mean').round(3))
print(T.pivot_table(index='q',columns='rb',values='c',aggfunc='size'))
# is rank the driver or cumulative impressions/time? fatigue vs prior clicks handled elsewhere.
# top-bin share of clicks by rank
T['top']=T.q>=5; print('share of clicks going to top-10% appeal items by rank'); print((T[T.c==1].groupby('rb').top.mean()).round(3).values, 'impression share',T.top.mean().round(3))
