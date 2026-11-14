# Gate for a fresh "hit" item by the shipped pick's state value W[n,e] (frozen at T) instead of by click count only.
import json, hashlib, numpy as np, pandas as pd
F='C:/Users/luka/Documents/Huawei/phase-2-round-2-input/feedback.jsonl'
R0=1736380800
cat=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv').set_index('itemID')
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
ev=[json.loads(l) for l in open(F,encoding='utf-8')]
ev=[e for e in ev if e['timestamp']<R0+5*86400]
ev.sort(key=lambda e:(e['user_id'],e['timestamp']))
NB=[1,2,3,4,5,7]; EB=[0,1,2,3,4,6,9]
nb=lambda n: sum(n>=b for b in NB)-1
eb=lambda e: sum(e>=b for b in EB)-1
def run(T):
    cut=R0+T*86400; W=np.zeros((len(NB),len(EB),2)); fe={}; test=[]; cur=None
    for e in ev:
        u=e['user_id']; t=e['timestamp']; c=e.get('clicked_item')
        if u!=cur: cur=u; st={}; snap=None; k=0
        if t<cut:
            for it in e['displayed_items']:
                s=st.get(it)
                if s and s[0]>0 and c:
                    a,b=nb(s[0]),eb(s[1]); W[a,b,0]+=(it==c); W[a,b,1]+=1
                if s is None and c and t>=R0 and st:      # first exposure, user already has history
                    x=fe.setdefault(it,[0,0]); x[0]+=(it==c); x[1]+=1
            for it in e['displayed_items']:
                s=st.get(it)
                if s is None: s=[0,0,0]; st[it]=s
                if it==c: s[0]+=1; s[1]=0; s[2]=t
                else: s[1]+=1
        else:
            if snap is None: snap={i:tuple(s) for i,s in st.items()}
            if c and any(s[0]>0 for s in snap.values()): test.append((u,t,k,c,set(e['displayed_items']),snap))
            k+=1
    return W,fe,test
for T in (2,3,4):
    W,fe,test=run(T)
    row=W[:,:,0].sum(1,keepdims=True)/np.maximum(W[:,:,1].sum(1,keepdims=True),1); Wt=(W[:,:,0]+20*row)/(W[:,:,1]+20)
    hits=sorted(((w+3.0)/(n+20),i,n) for i,(w,n) in fe.items() if n>=30)[::-1][:5]   # shrunk to 15 %
    print('T=%d hits (shrunk first-exposure win share, n):'%T,[(round(h,3),i[4:10],n) for h,i,n in hits])
    out=[]
    for u,t,k,c,sl,snap in test:
        cand=[i for i,s in snap.items() if s[0]>0 and vf.get(i,0)<=t<vt.get(i,0)]
        if not cand: continue
        ship=max(cand,key=lambda i:(snap[i][0],snap[i][2])); ws=Wt[nb(snap[ship][0]),eb(snap[ship][1])]
        hit=next(((h,i) for h,i,n in hits if i not in snap and vf.get(i,0)<=t<vt.get(i,0)),None)
        if hit is None or hit[1] not in sl: continue
        out.append(dict(u=u,k=k,ws=ws,nship=snap[ship][0],hv=hit[0],hw=hit[1]==c,sw=ship==c,son=ship in sl))
    d=pd.DataFrame(out); d['wb']=pd.cut(d.ws,[0,.15,.25,.35,.45,1]); d['d']=d.hw.astype(float)-d.sw.astype(float)
    g=d.groupby('wb',observed=False)
    res=pd.DataFrame({'n':g.size(),'users':g.u.nunique(),'hit':100*g.hw.mean(),'ship':100*g.sw.mean(),'diff':100*g.d.mean(),
        'se':100*g.apply(lambda x:(x.groupby('u').d.sum().std()*x.u.nunique()**.5/max(len(x),1)) if len(x)>1 else np.nan)})
    print(res.round(1).to_string())
    x=d[d.k<2]; print(' first 2 rows only:', x.groupby('wb',observed=False).d.agg(['size','mean']).round(3).to_dict('index'))
    for lo,hi in ((1,1),(2,2),(3,99)):
        x=d[(d.nship>=lo)&(d.nship<=hi)]; print('  nship %d-%d: n %d hit %.1f ship %.1f'%(lo,hi,len(x),100*x.hw.mean(),100*x.sw.mean()))
