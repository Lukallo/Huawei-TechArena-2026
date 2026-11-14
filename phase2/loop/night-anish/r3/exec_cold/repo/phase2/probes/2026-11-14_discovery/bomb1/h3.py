# H3: what sets the listener's threshold: impressions seen (rank), prior clicks, or time? And does user propensity change selectivity?
import pandas as pd, numpy as np, json
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
ev=pd.DataFrame([json.loads(l) for l in open(D+'feedback.jsonl')]).sort_values(['timestamp','event_id']).reset_index(drop=True)
ev['rk']=ev.groupby('user_id').cumcount(); ev['clk']=ev.clicked_item.apply(lambda c:isinstance(c,str)).astype(int)
ev['pc']=ev.groupby('user_id').clk.cumsum()-ev.clk; ev['gap']=ev.groupby('user_id').timestamp.diff()/3600
ev['el']=(ev.timestamp-ev.groupby('user_id').timestamp.transform('min'))/3600
# (1) at fixed rank, click rate vs elapsed hours since user's first event (tercile within rank)
s=ev[ev.rk.between(4,17)].copy(); s['et']=s.groupby('rk').el.transform(lambda x: pd.qcut(x,3,labels=False)); s['rb']=pd.cut(s.rk,[3,7,11,14,17])
print('click rate by rank bin x elapsed-time tercile (within rank)'); print(s.pivot_table(index='rb',columns='et',values='clk',aggfunc='mean').round(3)); print('median elapsed h',s.pivot_table(index='rb',columns='et',values='el',aggfunc='median').round(1))
# (2) future-clicks control for propensity: at fixed rank & user total clicks, does prior click count matter? use rank 10: prior clicks in 0..9 vs clicks in 11..19
u=ev.groupby('user_id').apply(lambda d: pd.Series({'a':d.clk[d.rk<8].sum(),'m':d.clk[(d.rk>=8)&(d.rk<12)].sum(),'b':d.clk[d.rk>=12].sum()}))
print('corr early(0-7) vs late(12-19) clicks per user',np.corrcoef(u.a,u.b)[0,1].round(3)); print(u.groupby('a').b.agg(['mean','size']).round(3).T)
# (3) selectivity by propensity: cross-fit appeal (other users, rank>=2), slate_acc at rank>=10 by user's click count in ranks 0-7
rng=np.random.default_rng(0); us=ev.user_id.unique(); ev['f']=ev.user_id.map(dict(zip(us,rng.integers(0,5,len(us)))))
L=ev.explode('displayed_items').rename(columns={'displayed_items':'itemID'}); L['c']=(L.itemID==L.clicked_item).astype(int)
out=[]
for f in range(5):
    g=L[(L.f!=f)&(L.rk>=2)].groupby('itemID').c.agg(['sum','size']); sc=(g['sum']+.7)/(g['size']+10)
    t=L[(L.f==f)&(L.clk==1)].copy(); t['s']=t.itemID.map(sc).fillna(.07)+1e-9*rng.random(len(t)); out.append(t)
T=pd.concat(out); T=T[T.groupby('event_id').c.transform('size')==3]; T=T[T.s==T.groupby('event_id').s.transform('max')]
T=T.join(u.a.rename('early'),on='user_id'); T['eb']=pd.cut(T.early,[-1,1,3,5,8]); T['rb']=pd.cut(T.rk,[-1,1,5,9,19])
print('slate_acc of cross-fit appeal: rank bin x early-click-count bin'); print(T.pivot_table(index='rb',columns='eb',values='c',aggfunc='mean').round(3)); print(T.pivot_table(index='rb',columns='eb',values='c',aggfunc='size'))
r=T.groupby('rb').c.agg(['mean','size']); r['se']=np.sqrt(r['mean']*(1-r['mean'])/r['size']); print(r.round(4))
# (4) x_pred state: gap between user's last feedback event and first x_pred row
xp=pd.read_csv(D+'x_pred.csv'); last=ev.groupby('user_id').timestamp.max(); fx=xp.groupby('user_id').timestamp.min()
print('x_pred users',xp.user_id.nunique(),'warm',fx.index.isin(last.index).sum(),' feedback users absent from x_pred',(~last.index.isin(fx.index)).sum())
