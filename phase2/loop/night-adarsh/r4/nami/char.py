import pandas as pd, numpy as np, pickle, sys
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'; sys.path.insert(0,H)
from replay import R, metrics
S=pickle.load(open('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/st.pkl','rb'))
st,rank,VF,VT=S['st'],S['rank'],S['VF'],S['VT']
def valid(i,t): return i in VF and VF[i]<=t<VT[i]
W=R[R.seg=='warm 1-click'].copy()
rows=[]
for r in W.itertuples():
    s=st[r.user]; once=[i for i,c in s['cnt'].items() if valid(i,r.ts)]
    assert all(s['cnt'][i]==1 for i in once)
    hit=next((i for i in rank if valid(i,r.ts)),None)
    hit2=next((i for i in rank if valid(i,r.ts) and i!=hit),None)
    p=r.p_r3; sl=set(r.slate)
    rows.append(dict(rowid=r.rowid,nonce=len(once),nev=s['nev'],nclk=s['nclk'],nexp=s['nclk']-len(once),
      shw=s['shw'].get(p,0),since=s['since'].get(p,0),hit=hit,hit2=hit2,
      pick_on=p in sl,hit_on=hit in sl,other_once_on=any(i in sl for i in once if i!=p),
      click_pick=r.click==p, click_hit=r.click==hit, click_hit2=r.click==hit2, click_oonce=(r.click in once and r.click!=p),
      q_pick=r.q.get(p,0),q_hit=r.q.get(hit,0),q_hit2=r.q.get(hit2,0),q_bestonce=max(r.q.get(i,0) for i in once),
      pick_is_hit=p==hit))
D=pd.DataFrame(rows); W=W.merge(D,on='rowid')
W.to_pickle('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/W.pkl')
W['nob']=W.nonce.clip(upper=3)
pd.set_option('display.width',250)
print(W.groupby('nob').agg(rows=('rowid','size'),users=('user','nunique'),nev=('nev','median'),nclk=('nclk','mean'),nexp=('nexp','mean'),
  clicked=('clicked','mean'),slate=('n_slate','mean'),shw=('shw','mean'),since=('since','mean'),pick_on=('pick_on','mean'),hit_on=('hit_on','mean'),
  pick_is_hit=('pick_is_hit','mean'),q_pick=('q_pick','mean'),q_hit=('q_hit','mean'),q_hit2=('q_hit2','mean'),q_best=('q_bestonce','mean')).round(3).T)
c=W[W.clicked]
print('clicked rows: share of clicks going to pick/hit/hit2/other-once/else by nob')
for k,g in c.groupby('nob'):
    print(k,len(g),'pick',round(g.click_pick.mean(),3),'hit',round(g.click_hit.mean(),3),'hit2',round(g.click_hit2.mean(),3),'oonce',round(g.click_oonce.mean(),3))
print('by since of pick (nonce=1):')
g1=W[W.nonce==1]; g1['sb']=g1.since.clip(upper=6)
print(g1.groupby('sb').agg(rows=('rowid','size'),q_pick=('q_pick','mean'),q_hit=('q_hit','mean'),q_hit2=('q_hit2','mean'),pick_on=('pick_on','mean'),hit_on=('hit_on','mean')).round(3).T)
g1['nb']=g1.nev.clip(upper=20)//4
print(g1.groupby('nb').agg(rows=('rowid','size'),q_pick=('q_pick','mean'),q_hit=('q_hit','mean')).round(3).T)
