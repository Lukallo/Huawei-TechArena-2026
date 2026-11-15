import pandas as pd, numpy as np, pickle, sys
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'; sys.path.insert(0,H)
from replay import R, metrics
S=pickle.load(open('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/st.pkl','rb'))
st,rank,pc,co,nci,VF,VT=S['st'],S['rank'],S['pc'],S['co'],S['nci'],S['VF'],S['VT']
def valid(i,t): return i in VF and VF[i]<=t<VT[i]
W=pd.read_pickle('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/W.pkl')
base=dict(zip(R.rowid,R.p_r3))
def md(i,s): c=1; sh=s['shw'].get(i,1); num=c-0.1*(sh-c); return num/(1+0.1*s['since'].get(i,0)) if num>0 else num
# ties within missdecay score
tb={'pop':lambda i,s:pc.get(i,0),'users':lambda i,s:nci.get(i,0),'old':lambda i,s:-s['last'][i],
    'newest_vf':lambda i,s:VF[i],'late_vt':lambda i,s:VT[i],'early_vt':lambda i,s:-VT[i],
    'cotie':lambda i,s:sum(co.get(i,{}).get(j,0) for j in s['cnt'] if j!=i)}
ntie=0
for name,f in tb.items():
    alt=dict(base); ch=0
    for r in W.itertuples():
        if r.nonce<2: continue
        s=st[r.user]; once=[i for i in s['cnt'] if valid(i,r.ts)]
        sc={i:round(md(i,s),9) for i in once}; top=max(sc.values()); T=[i for i in once if sc[i]==top]
        if len(T)<2: continue
        ntie+=1
        p=max(T,key=lambda i:(f(i,s),s['last'][i]))
        if p!=r.p_r3: alt[r.rowid]=p; ch+=1
    m=metrics(alt); print(name,ch,{k:round(m[k],3) for k in ['d_off','se_off','d_off_h0','d_off_h1','d_real','se_real']})
print('tie rows',ntie//len(tb))
# on-slate share of switch targets
for kind in ['hit','hit2']:
    w=W[(W.nonce==1)&(W.since>=2)&(W[kind]!=W.p_r3)]
    on=np.array([t in sl for t,sl in zip(w[kind],w.slate)])
    print(kind,'targets on slate',on.mean().round(3),'q_pick on those rows',w.q_pick.mean().round(3),'q_pick where target off slate',w.q_pick[~on].mean().round(3))
# what does the hit score for new users when on slate?
nu=R[R.seg=='new user']; qh=np.array([d.get(p,0) for d,p in zip(nu.q,nu.p_r3)]); print('new-user hit q',qh.mean().round(3))
