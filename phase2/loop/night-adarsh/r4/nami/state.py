# Build per-row state for warm 1-click rows (pre-round feedback only) -> st.pkl
import pandas as pd, numpy as np, collections, pickle, sys
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'
sys.path.insert(0,H)
from replay import R
F=pd.read_csv(H+'d_r2/feedback_long.csv')
cat=pd.read_csv(H+'d_r2/catalog.csv'); VF=dict(zip(cat.itemID,cat.valid_from)); VT=dict(zip(cat.itemID,cat.valid_to))
def valid(i,t): return i in VF and VF[i]<=t<VT[i]
F=F.sort_values(['user_id','timestamp','event_id'])
# per event
ev=F.groupby('event_id',sort=False).agg(user=('user_id','first'),t=('timestamp','first'))
clk=F[F.clicked==1].groupby('event_id').itemID.first()
ev['click']=clk.reindex(ev.index)
disp=F.groupby('event_id',sort=False).itemID.apply(tuple)
ev['disp']=disp.reindex(ev.index)
ev=ev.sort_values(['user','t'])
users=set(R.user[R.seg=='warm 1-click'])
st={}
for u,g in ev.groupby('user',sort=False):
    if u not in users: continue
    cnt,shw,since,last={}, {}, {}, {}
    nev=0;nclk=0
    for j,(t,c,ds) in enumerate(zip(g.t,g.click,g.disp)):
        nev+=1
        for i in ds:
            shw[i]=shw.get(i,0)+1
            if i in last and i!=c: since[i]=since.get(i,0)+1
        if isinstance(c,str):
            nclk+=1; cnt[c]=cnt.get(c,0)+1; last[c]=j; since[c]=0
    st[u]=dict(cnt=cnt,shw=shw,since=since,last=last,nev=nev,nclk=nclk,tlast=g.t.iloc[-1])
# prev-round ranking (as new_user_item)
tmax=ev.t.max(); lo=tmax-5*86400
pc=ev[(ev.t>=lo)&ev.click.notna()].click.value_counts()
rank=list(pc.index[:50])
# co-click: item -> Counter of other items by distinct users who clicked both
uc=ev[ev.click.notna()].groupby('user').click.apply(lambda s: set(s))
co=collections.defaultdict(collections.Counter)
for u,s in uc.items():
    for a in s:
        for b in s:
            if a!=b: co[a][b]+=1
nclk_item=ev[ev.click.notna()].groupby('click').user.nunique().to_dict()
pickle.dump(dict(st=st,rank=rank,pc=pc.to_dict(),co=dict(co),nci=nclk_item,VF=VF,VT=VT),open('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/st.pkl','wb'))
print(len(st),'users', rank[:3], pc.iloc[:3].tolist())
