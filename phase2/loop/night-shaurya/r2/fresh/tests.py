import sys; sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import score_warm as sw, numpy as np, pandas as pd, time
D=sw.data(); H,V=D['hist'],D['valid']; w=D['warm']
T0=min(e[0] for h in H.values() for e in h.events); R1=T0+3*86400
def rep(name,fn):
    r=sw.score(fn).loc['select d1-3']
    print(f"{name:45s} differ {r.differ:5.1f} on {r.onslate:5.1f} dLB {r.dLB:+.2f} +- {r.seLB:.2f} (z {r.z:+.1f})  h2h {r.h2h_d:+.2f} +- {r.se_h2h:.2f} n={int(r.h2h_n)}",flush=True)
    return r
def ms(v):
    c,s,since=v[0],v[1],v[2]; num=c-0.1*(s-c); return num/(1+0.1*since) if num>0 else num
# ---------- H1 per-user MNL utilities
def fit(h,lam,mu,hl,outside,cond):
    ev=h.events
    if cond: ev=[e for e in ev if e[2] is not None]
    items=sorted({i for e in ev for i in e[1]}|{e[2] for e in ev if e[2] is not None}); ix={i:k for k,i in enumerate(items)}
    n=len(items); A=np.zeros((len(ev),n)); Y=np.zeros((len(ev),n)); W=np.ones(len(ev))
    tl=h.events[-1][0]
    for k,(t,its,c) in enumerate(ev):
        for i in its: A[k,ix[i]]=1
        if c is not None: A[k,ix[c]]=1; Y[k,ix[c]]=1
        if hl: W[k]=0.5**((tl-t)/86400/hl)
    th=np.full(n,mu,float)
    for _ in range(60):
        E=A*np.exp(th); Z=E.sum(1,keepdims=True)+(1.0 if outside else 0.0); P=E/np.maximum(Z,1e-12)
        g=(W[:,None]*(Y-P)).sum(0)-lam*(th-mu); hd=(W[:,None]*P*(1-P)).sum(0)+lam
        th=th+np.clip(g/hd,-1,1)
    return dict(zip(items,th))
def mk_mnl(lam,mu,hl,outside,cond):
    TH={u:fit(h,lam,mu,hl,outside,cond) for u,h in H.items() if any(e[2] is not None for e in h.events)}
    idm={id(h):u for u,h in H.items()}
    def pick(h,ts,valid):
        th=TH[idm[id(h)]]; best=None;bs=None
        for it,v in h.stats.items():
            if v[0]<=0 or not valid(it,ts): continue
            sc=(round(th.get(it,-9),6),ms(v),v[4])
            if bs is None or sc>bs: best,bs=it,sc
        return best
    return pick
t=time.time()
for lam,mu,hl,outside,cond in [(1,-1,None,True,False),(0.3,-1,None,True,False),(3,-1,None,True,False),(1,-2,None,True,False),(1,-1,6,True,False),(1,0,None,False,True),(0.3,0,None,False,True),(1,0,6,False,True)]:
    rep(f"H1 MNL lam={lam} mu={mu} hl={hl} out={outside} cond={cond}",mk_mnl(lam,mu,hl,outside,cond))
print('t',time.time()-t,flush=True)
# ---------- H2 empirical calibration table from round-1 events (history only)
def build_table(cap=(6,6,6),clicked_only=True):
    N={};K={}
    for h in H.values():
        st={}
        for (t,its,c) in h.events:
            ds=list(its)
            if c is not None and c not in ds: ds.append(c)
            if t>=R1 and (c is not None or not clicked_only):
                for it in ds:
                    d=st.get(it)
                    if d and d[0]>0:
                        key=(min(d[0],cap[0]),min(d[1]-d[0],cap[1]),min(d[2],cap[2]))
                        N[key]=N.get(key,0)+1; K[key]=K.get(key,0)+(it==c)
            for it in ds:
                d=st.setdefault(it,[0,0,0]); d[1]+=1
                if d[0]>0 and it!=c: d[2]+=1
            if c is not None: d=st[c]; d[0]+=1; d[2]=0
    return N,K
def mk_table(cap,alpha,clicked_only=True):
    N,K=build_table(cap,clicked_only); p0=sum(K.values())/sum(N.values())
    def pick(h,ts,valid):
        best=None;bs=None
        for it,v in h.stats.items():
            if v[0]<=0 or not valid(it,ts): continue
            key=(min(v[0],cap[0]),min(v[1]-v[0],cap[1]),min(v[2],cap[2]))
            n=N.get(key,0);k=K.get(key,0)
            sc=(round((k+alpha*p0)/(n+alpha),4),ms(v),v[4])
            if bs is None or sc>bs: best,bs=it,sc
        return best
    return pick
for cap,alpha,co in [((6,6,6),20,True),((8,8,8),20,True),((5,4,5),50,True),((6,6,6),20,False)]:
    rep(f"H2 table cap={cap} a={alpha} clicked_only={co}",mk_table(cap,alpha,co))
# ---------- H3 weak-warm -> popular item
def mk_pop(tau,maxshown):
    def pick(h,ts,valid):
        best=max((ms(v) for it,v in h.stats.items() if v[0]>0 and valid(it,ts)),default=None)
        if best is None or best>=tau: return None
        p=sw.prev_round_item(ts,valid)
        if p is None: return None
        v=h.stats.get(p)
        if v is not None and v[0]==0 and v[1]>maxshown: return None
        return p
    return pick
for tau,mx in [(0.5,0),(0.8,0),(1.0,0),(1.0,99),(1.3,0)]:
    rep(f"H3 pop if top<{tau} maxshown={mx}",mk_pop(tau,mx))
