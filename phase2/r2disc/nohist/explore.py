import pandas as pd, numpy as np, json, collections, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
I2='C:/Users/luka/Documents/Huawei/phase-2-round-2-input/'; I1='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800; R1=1736812800; R2=1737244800
cat=pd.read_csv(I2+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
cat1=pd.read_csv(I1+'catalog.csv')
print('cat2',len(cat),'cat1',len(cat1),'common',len(set(cat.itemID)&set(cat1.itemID)))
print('cat2 lifetimes days',((cat.valid_to-cat.valid_from)/86400).describe().round(2).to_dict())
print('cat2 valid_from rel R1 start (days) quantiles',((cat.valid_from-R1)/86400).quantile([0,.1,.25,.5,.75,.9,1]).round(2).to_dict())
print('cat2 valid_to rel R1 start (days)',((cat.valid_to-R1)/86400).quantile([0,.1,.25,.5,.75,.9,1]).round(2).to_dict())
print('cat2 items valid whole r2 window',((cat.valid_from<=R1)&(cat.valid_to>=R2)).sum(),' valid at start',((cat.valid_from<=R1)&(cat.valid_to>R1)).sum(),'new in window (vf>R1)',(cat.valid_from>R1).sum(),'vf==R1',(cat.valid_from==R1).sum())
ev=collections.defaultdict(list); n=0
for l in open(I2+'feedback.jsonl'):
    e=json.loads(l); ev[e['user_id']].append((e['timestamp'],tuple(e['displayed_items']),e['clicked_item'])); n+=1
for u in ev: ev[u].sort()
pd.to_pickle(dict(ev),'ev2.pkl')
ts=np.array([e[0] for E in ev.values() for e in E]); print('events',n,'pre',(ts<R0).sum(),'r1',((ts>=R0)&(ts<R1)).sum(),'>=R1',(ts>=R1).sum(),'min day rel R0',(ts.min()-R0)/86400)
sz=np.array([len(e[1]) for E in ev.values() for e in E]); print('slate size pre',sz[ts<R0].mean(),'r1',sz[ts>=R0].mean(),'click rate pre',np.mean([e[2] is not None for E in ev.values() for e in E if e[0]<R0]),'r1',np.mean([e[2] is not None for E in ev.values() for e in E if e[0]>=R0]))
xp=pd.read_csv(I2+'x_pred.csv')
def cls(u,t):
    E=ev.get(u)
    if not E: return 'new_user'
    cl={e[2] for e in E if e[2]}
    if not cl: return 'no_click'
    if any(vf.get(i,9e18)<=t<vt.get(i,0) for i in cl): return 'has_valid'
    return 'expired'
xp['cls']=[cls(u,t) for u,t in zip(xp.user_id,xp.timestamp)]
print(xp.cls.value_counts(normalize=True).round(4).to_dict()); print(xp.groupby('cls').user_id.nunique().to_dict())
xp['day']=((xp.timestamp-R1)//86400)
print(pd.crosstab(xp.day,xp.cls,normalize='index').round(3).to_string())
# users with feedback: n events / clicks for no_click and expired
for c in ['no_click','expired']:
    us=xp[xp.cls==c].user_id.unique()
    print(c,'users',len(us),'median events',np.median([len(ev[u]) for u in us]),'median clicks',np.median([sum(1 for e in ev[u] if e[2]) for u in us]),'share with r1 events',np.mean([any(e[0]>=R0 for e in ev[u]) for u in us]))
xp.to_pickle('xp2.pkl')
# round-1 analogue: users in r1 with no pre-round feedback
r1u={u for u,E in ev.items() if any(e[0]>=R0 for e in E)}; nopre={u for u in r1u if not any(e[0]<R0 for e in ev[u])}
noprecl={u for u in r1u if not any(e[0]<R0 and e[2] for e in ev[u])}
print('r1 users',len(r1u),'no pre-round feedback',len(nopre),'no pre-round click',len(noprecl))
for nm,U in [('nopre',nopre),('noprecl_but_fb',noprecl-nopre),('warm',r1u-noprecl)]:
    E=[e for u in U for e in ev[u] if e[0]>=R0]
    print(nm,'r1 rows',len(E),'click rate',np.mean([e[2] is not None for e in E]).round(3),'slate size',np.mean([len(e[1]) for e in E]).round(2))
