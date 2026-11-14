# Emulated round 2: state-table rule (frozen) and forward-propagated state rule vs shipped (most-clicked, tie most recent)
import json, sys, hashlib, numpy as np, pandas as pd
F='C:/Users/luka/Documents/Huawei/phase-2-round-2-input/feedback.jsonl'
R0=1736380800
cat=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv').set_index('itemID')
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
ev=[json.loads(l) for l in open(F,encoding='utf-8')]
ev=[e for e in ev if e['timestamp']<R0+5*86400]
ev.sort(key=lambda e:(e['user_id'],e['timestamp']))
NB=[1,2,3,4,5,7]; EB=[0,1,2,3,4,6,9]
def nb(n): return sum(n>=b for b in NB)-1
def eb(e): return sum(e>=b for b in EB)-1
def run(T):
    cut=R0+T*86400
    W=np.zeros((len(NB),len(EB),2)); Q=np.zeros((len(NB),len(EB),2))
    test=[]; cur=None
    for e in ev:
        u=e['user_id']; t=e['timestamp']; c=e.get('clicked_item')
        if u!=cur: cur=u; st={}; snap=None; k=0; nh=0
        if t<cut:
            for it in e['displayed_items']:
                s=st.get(it)
                if s and s[0]>0:
                    a,b=nb(s[0]),eb(s[1]); Q[a,b,0]+=(it==c); Q[a,b,1]+=1
                    if c: W[a,b,0]+=(it==c); W[a,b,1]+=1
            for it in e['displayed_items']:
                s=st.get(it)
                if s is None: s=[0,0,0,0]; st[it]=s
                s[3]+=1
                if it==c: s[0]+=1; s[1]=0; s[2]=t
                else: s[1]+=1
            nh+=1
        else:
            if snap is None: snap={i:tuple(s) for i,s in st.items() if s[0]>0}; nhist=max(nh,1)
            if c and snap:
                test.append((u,t,k,c,set(e['displayed_items']),snap,nhist))
            k+=1
    return W,Q,test
def smooth(M,m=20):
    row=M[:,:,0].sum(1,keepdims=True)/np.maximum(M[:,:,1].sum(1,keepdims=True),1)
    return (M[:,:,0]+m*row)/(M[:,:,1]+m)
def prop(n,e,f,k,Wt,Qt,memo):
    key=(n,e,round(f,2),k)
    if key in memo: return memo[key]
    d={(n,e):1.0}
    for _ in range(k):
        d2={}
        for (a,b),p in d.items():
            q=Qt[nb(a),eb(b)]
            for s2,p2 in (((a,b),p*(1-f)),((min(a+1,8),0),p*f*q),((a,min(b+1,10)),p*f*(1-q))):
                d2[s2]=d2.get(s2,0)+p2
        d=d2
    v=sum(p*Wt[nb(a),eb(b)] for (a,b),p in d.items()); memo[key]=v; return v
def score(T):
    W,Q,test=run(T); Wt=smooth(W); Qt=smooth(Q); memo={}
    out=[]
    for u,t,k,c,sl,snap,nh in test:
        cand=[i for i in snap if vf.get(i,0)<=t<vt.get(i,0)]
        if not cand: continue
        ship=max(cand,key=lambda i:(snap[i][0],snap[i][2]))
        tab=max(cand,key=lambda i:(Wt[nb(snap[i][0]),eb(snap[i][1])],snap[i][0],snap[i][2]))
        fw=max(cand,key=lambda i:(prop(snap[i][0],snap[i][1],min(1,snap[i][3]/nh),min(k,14),Wt,Qt,memo),snap[i][0],snap[i][2]))
        # hybrid: forward rule only if its propagated value beats shipped's by margin
        ps=prop(snap[ship][0],snap[ship][1],min(1,snap[ship][3]/nh),min(k,14),Wt,Qt,memo)
        pf=prop(snap[fw][0],snap[fw][1],min(1,snap[fw][3]/nh),min(k,14),Wt,Qt,memo)
        hy=fw if pf>ps+0.05 else ship
        h=int(hashlib.md5(u.encode()).hexdigest(),16)%2
        r=dict(u=u,k=k,h=h,eship=snap[ship][1])
        for nm,p in (('ship',ship),('tab',tab),('fw',fw),('hy',hy)):
            r[nm+'_on']=p in sl; r[nm+'_w']=p==c; r[nm+'_d']=p!=ship
        out.append(r)
    d=pd.DataFrame(out); d.to_pickle('emu_T%s.pkl'%T)
    print('T=%s rows %d'%(T,len(d)))
    us=d.u.unique(); rng=np.random.default_rng(0); g=d.groupby('u')
    for nm in ('ship','tab','fw','hy'):
        on=d[nm+'_on'].mean(); os_=d.loc[d[nm+'_on'],nm+'_w'].mean(); lb=d[nm+'_w'].mean()
        diff=(d[nm+'_w'].astype(float)-d.ship_w.astype(float))
        per=diff.groupby(d.u).sum(); cnt=d.groupby('u').size()
        bs=[]
        for _ in range(300):
            ix=rng.integers(0,len(per),len(per)); bs.append(per.values[ix].sum()/cnt.values[ix].sum())
        both=d[d[nm+'_on']&d.ship_on&d[nm+'_d']]
        h2h=(both[nm+'_w'].astype(float)-both.ship_w.astype(float))
        hh=[ (d[d.h==x][nm+'_w'].mean()-d[d.h==x].ship_w.mean())*100 for x in (0,1)]
        print('%-5s on %.1f os %.1f LB %.2f dLB %+.2f (SE %.2f) halves %+.2f/%+.2f differs %.1f%% h2h n=%d d=%+.1f (SE %.1f)'%(nm,100*on,100*os_,100*lb,100*diff.mean(),100*np.std(bs),hh[0],hh[1],100*d[nm+'_d'].mean(),len(both),100*h2h.mean() if len(both) else 0,100*h2h.std()/max(len(both),1)**.5 if len(both) else 0))
    # shipped pick by frozen exposure-since-last-click and row index
    d['eb']=pd.cut(d.eship,[0,1,2,3,6,9,999],right=False); d['kb']=pd.cut(d.k,[0,2,5,9,99],right=False)
    print((100*d[d.ship_on].groupby(['eb','kb'],observed=False).ship_w.mean().unstack()).round(1).to_string())
    print(d[d.ship_on].groupby(['eb','kb'],observed=False).size().unstack().to_string())
    for kb,x in d.groupby('kb',observed=False):
        print('k',kb,'n',len(x),' '.join('%s dLB %+.2f'%(nm,100*(x[nm+'_w'].mean()-x.ship_w.mean())) for nm in ('tab','fw','hy')))
for T in (4,3,2): score(T)
