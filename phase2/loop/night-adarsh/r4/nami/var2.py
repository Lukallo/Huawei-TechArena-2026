import pandas as pd, numpy as np, pickle, sys
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'; sys.path.insert(0,H)
from replay import R, metrics
S=pickle.load(open('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/st.pkl','rb'))
st,rank,pc,co,nci,VF,VT=S['st'],S['rank'],S['pc'],S['co'],S['nci'],S['VF'],S['VT']
def valid(i,t): return i in VF and VF[i]<=t<VT[i]
W=pd.read_pickle('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/W.pkl')
base=dict(zip(R.rowid,R.p_r3))
def tgt(r,kind):
    s=st[r.user]; seen=s['shw']
    if kind=='hit': return r.hit
    if kind=='hit2': return r.hit2
    if kind=='unseen': return next((i for i in rank[:5] if valid(i,r.ts) and i not in seen),None)
    if kind=='unseen_or_hit2':
        return r.hit if r.hit not in seen else (r.hit2 if r.hit2 not in seen else None)
    if kind=='cotop':   # item clicked by most distinct users among clickers of the pick, valid
        c=co.get(r.p_r3,{}); 
        for i,n in c.most_common(20):
            if valid(i,r.ts) and i not in s['cnt']: return i
        return None
out=[];n=0
for kind in ['hit','hit2','unseen','unseen_or_hit2','cotop']:
  for seg in ['1','2+']:
    for cond in ['since','shw']:
      for k in [2,3,5,8]:
        n+=1; alt=dict(base); ch=0
        for r in W.itertuples():
            if (r.nonce==1)!=(seg=='1'): continue
            v=r.since if cond=='since' else r.shw-1
            if v<k: continue
            t=tgt(r,kind)
            if t is None or t==r.p_r3: continue
            alt[r.rowid]=t; ch+=1
        if ch==0: continue
        m=metrics(alt); m.update(kind=kind,seg=seg,cond=cond,k=k,ch=ch); out.append(m)
D=pd.DataFrame(out); D['z0']=0
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
print(n,'variants'); print(D[['kind','seg','cond','k','ch','d_off','se_off','d_off_h0','d_off_h1','d_real']].round(3).to_string())
D.to_pickle('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/var2.pkl')
