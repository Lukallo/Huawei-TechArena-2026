import numpy as np, pandas as pd, sys, bisect
sys.path.insert(0,'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
pd.set_option('display.width',250)
from replay import R, metrics, scores
x=pd.read_pickle('rep_r2.pkl'); assert (x.rowid.values==R.rowid.values).all()
fb=pd.read_parquet('C:/ta/data/r2in/feedback_long.parquet',columns=['event_id','user_id','timestamp']).drop_duplicates('event_id')
g=fb[fb.timestamp>=1736380800].groupby('user_id').size(); pre=fb[fb.timestamp<1736380800].groupby('user_id').size()
x['r1ev']=x.user_id.map(g).fillna(0).astype(int); x['preev']=x.user_id.map(pre).fillna(0).astype(int)
x['k']=x.groupby('user_id').timestamp.rank(method='first').astype(int)-1
x['depth']=x.r1ev+x.k   # game events before the row, assuming every x_pred row becomes an event
print('r1 game events per user (warm users):', x[x.seg.isin(['fav','tie','1click'])].drop_duplicates('user_id').r1ev.describe().round(1).to_dict())
w=x.seg.isin(['fav','tie','1click']).values
u=pd.factorize(x.user_id)[0]; ck=R.clicked.values; h=R.half.values
qd=R.q.values
def q(k): return np.array([d.get(p,0.0) if p is not None else 0.0 for p,d in zip(x[k],qd)])
def boot(d,den,B=300):
    gg=np.bincount(u,weights=d); rng=np.random.default_rng(0); n=len(gg)
    return np.std([gg[rng.integers(0,n,n)].sum()/den for _ in range(B)])*100
qc=q('p_count'); rows=[]
bins=[(0,14,'0-14 (few r1 events)'),(15,19,'15-19'),(20,24,'20-24'),(25,29,'25-29')]
for lo,hi,nm in bins:
    m=w&(x.depth.values>=lo)&(x.depth.values<=hi)
    for k in [(0.05,0.1),(0.1,0.1),(0.2,0.1),(0.3,0.1),(0.1,0),(0.1,0.2)]:
        d=np.where(m,q('p_'+str(k))-qc,0)
        rows.append(dict(depth=nm,rows=int(m.sum()),rule=str(k),differ=np.mean(x['p_'+str(k)].values[m]!=x.p_count.values[m]).round(3),
          d_off=d.sum()/m.sum()*100,se=boot(d,m.sum()),h0=d[h==0].sum()/(m&(h==0)).sum()*100,h1=d[h==1].sum()/(m&(h==1)).sum()*100))
t=pd.DataFrame(rows); print(t.pivot(index='rule',columns='depth',values='d_off').round(2).to_string())
print(t[t.rule=='(0.1, 0.1)'].round(2).to_string())
# paired: m=0.2 vs 0.1 and 0.05 vs 0.1 by depth
for a in [(0.05,0.1),(0.2,0.1),(0.3,0.1)]:
    for lo,hi,nm in bins:
        m=w&(x.depth.values>=lo)&(x.depth.values<=hi); d=np.where(m,q('p_'+str(a))-q('p_(0.1, 0.1)'),0)
        print(a,'vs (0.1,0.1)',nm,round(d.sum()/m.sum()*100,2),'se',round(boot(d,m.sum()),2),'h0/h1',round(d[h==0].sum()/(m&(h==0)).sum()*100,2),round(d[h==1].sum()/(m&(h==1)).sum()*100,2))
# absolute level by depth: p_r3 official and count
for lo,hi,nm in bins:
    m=w&(x.depth.values>=lo)&(x.depth.values<=hi); print(nm,'count',round(qc[m].mean()*100,2),'r3',round(q('p_(0.1, 0.1)')[m].mean()*100,2),'n_slate',round(x.n_slate.values[m].mean(),2),'1-item',round((x.n_slate.values[m]==1).mean(),3))
