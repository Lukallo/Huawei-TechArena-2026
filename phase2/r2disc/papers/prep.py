# builds flat per-(row,candidate) and per-(row,candidate,past click) arrays for emulated round 2 at several T
import pandas as pd, numpy as np, hashlib, sys
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
cat=pd.read_csv(I+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
for Td in [2.0,3.0,4.0]:
    T=R0+int(Td*86400)
    C=[]; K=[]  # C: cand rows ; K: (cand idx, age days at row time, click-index recency rank (0=latest click), gap info)
    ci=0
    for u,E in ev.items():
        H=[e for e in E if e[0]<T]; Te=[e for e in E if e[0]>=T and e[2] is not None]
        if not Te: continue
        clk=[(e[0],e[2]) for e in H if e[2]]
        if not clk: continue
        n=len(clk); per={}
        for k,(ts,it) in enumerate(clk): per.setdefault(it,[]).append((ts,n-1-k))
        # shown-not-clicked after last click per item
        half=int(hashlib.md5(u.encode()).hexdigest(),16)%2
        for e in Te:
            ts=e[0]; sl=set(e[1])
            for it,L in per.items():
                if not (vf.get(it,9e18)<=ts<vt.get(it,0)): continue
                C.append((e[4],u,half,ts,it,it in sl,e[2]==it,len(L),L[-1][0],n,len(per)))
                for (t,r) in L: K.append((ci,(ts-t)/86400.,r,(T-t)/86400.))
                ci+=1
    C=pd.DataFrame(C,columns='rowid user half ts item on_slate won nclk last_clk u_ncl u_nit'.split())
    K=np.array(K)
    pd.to_pickle((C,K),f'flat_T{Td}.pkl'); print(Td,C.shape,K.shape,C.rowid.nunique())
    a=K[:,1]; print('age days quantiles',np.quantile(a,[0,.01,.1,.25,.5,.75,.9,1]).round(3))
