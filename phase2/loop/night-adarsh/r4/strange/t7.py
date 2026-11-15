import numpy as np, pandas as pd, sys
sys.path.insert(0,'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
from replay import R, scores
N=R[R.seg=='new user'].copy(); N['d']=N.day
print('new-user rows',len(N),'our submitted items:',N.p_r2ad.value_counts(normalize=True).round(3).values[:5], 'p_nu items', N.p_nu.nunique())
wa,qa=scores(R.p_r2ad.values); N['qa']=qa[N.index]; w3,q3=scores(R.p_r3.values); N['q3']=q3[N.index]
tot=0; alone=0; up=0.0
for (d,o),g in N.groupby(['d','p_r2ad']):
    oth=N[(N.d==d)&(N.p_r2ad!=o)]
    if len(oth)<30: continue
    pres=np.mean([o in s for s in oth.slate])       # share of other new-user rows that day with o on the slate (so offered by a rival)
    tot+=len(g); alone+=len(g)*(1-pres); 
    dif=g[g.p_r3!=o]; up+=(1-pres)*(dif.q3/np.clip(1-dif.qa,1e-3,None)-dif.q3).sum()
print('rows covered',tot,'| est. share of new-user rows where our submitted item was offered by nobody else:',round(alone/tot,3))
print('estimated under-credit of the round-3 new-user pick in replay (IIA renormalisation):',round(up/len(R)*100,2),'official pts')
print('new-user mean q: submitted',N.qa.mean().round(3),'r3 pick',N.q3.mean().round(3),'| mean slate size',N.n_slate.mean().round(2))
