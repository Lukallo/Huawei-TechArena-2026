import pandas as pd, numpy as np, pickle, sys
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'; sys.path.insert(0,H)
from replay import R, metrics
S=pickle.load(open('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/st.pkl','rb'))
st,rank,pc,co,nci,VF,VT=S['st'],S['rank'],S['pc'],S['co'],S['nci'],S['VF'],S['VT']
def valid(i,t): return i in VF and VF[i]<=t<VT[i]
W=pd.read_pickle('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/W.pkl')
base=dict(zip(R.rowid,R.p_r3))
rules={
 'recent':   lambda i,s,o: s['last'][i],
 'fewshow':  lambda i,s,o: (-s['shw'].get(i,1), s['last'][i]),
 'fewsince': lambda i,s,o: (-s['since'].get(i,0), s['last'][i]),
 'pop_prev': lambda i,s,o: (pc.get(i,0), s['last'][i]),
 'pop_users':lambda i,s,o: (nci.get(i,0), s['last'][i]),
 'newest':   lambda i,s,o: (VF[i], s['last'][i]),
 'coclk':    lambda i,s,o: (sum(co.get(i,{}).get(j,0) for j in o if j!=i), s['last'][i]),
 'oldest_click': lambda i,s,o: -s['last'][i],
 'most_shown': lambda i,s,o: (s['shw'].get(i,1), s['last'][i]),
 'expiring_last': lambda i,s,o: (VT[i], s['last'][i]),
}
res=[]; P={}
for name,f in rules.items():
    alt=dict(base)
    for r in W.itertuples():
        if r.nonce<2: continue
        s=st[r.user]; once=[i for i,c in s['cnt'].items() if valid(i,r.ts)]
        alt[r.rowid]=max(once,key=lambda i:f(i,s,once))
    P[name]=alt
    m=metrics(alt); m['rule']=name; res.append(m)
pickle.dump(P,open('C:/ta/night-adarsh/phase2/loop/night-adarsh/r4/nami/P_pick.pkl','wb'))
pd.set_option('display.width',250)
print(pd.DataFrame(res).set_index('rule')[['differ','d_real','se_real','d_off','se_off','d_off_h0','d_off_h1']].round(3))
