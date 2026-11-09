#!/usr/bin/env python3
"""box6 R136 state calibration on the best quality/empty combo (QS .24 QRHO .15 empty .60 c0 +.039)."""
import json
import numpy as np
W='/home/dcvetkovic/work/perftest/box6_jobs/r6/work_c4/twin3'
tw=np.load(f'{W}/twin.npz'); tm=np.load(f'{W}/train.npz'); tr=np.load(f'{W}/truth.npz',allow_pickle=True)
P=json.loads(str(tr['params'])); C=tw['C']; rep=tw['rep']; Lev=tw['Lev']; eu=tm['e_user'].astype(np.int64); ets=tm['e_ts'].astype(np.int64)
U,V,LPI,E,G,lab,mg,ZU=(tr[k] for k in ('U','V','LPI','E','G','lab','mg','ZU')); NI=50000; NU=54456
z=(P['beta']*np.einsum('nd,nkd->nk',U[eu],V[C]) + P['a']*LPI[eu[:,None],lab[C]]
   + P['b']*np.einsum('nd,nkd->nk',E[eu],G[C]-mg[lab[C]]) + P['gamma']*rep.astype(np.float64)).astype(np.float64)
cu=(P['c0']+P['sigma']*ZU[eu]).astype(np.float64)
imp=np.log1p(np.bincount(C.ravel(),minlength=NI).astype(float)); imp=(imp-imp.mean())/imp.std(); qn=np.random.default_rng(12).standard_normal(NI)
q=(.24*(.15*imp+np.sqrt(1-.15**2)*qn))[C]; zq=z+q; base=cu+.60*(Lev==0)+.039
warm=np.bincount(tw['Wu'],minlength=NU); TGT=.629016
def state_sample(dc,ds,lam,s,seed=7):
    y=np.zeros_like(zq,dtype=np.int8); e=np.minimum(warm*dc,5.0).astype(float); rr=np.random.default_rng(seed); order=np.lexsort((ets,eu))
    for i in order:
        u=eu[i]; ce=base[i]-lam*e[u]+s; mx=max(zq[i].max(),ce); ez=np.exp(zq[i]-mx); den=ez.sum()+np.exp(ce-mx); p=ez/den
        k=int(np.searchsorted(np.cumsum(p),rr.random())); hit=k<10
        if hit: y[i,k]=1
        e[u]=min(5.0,max(0.0,e[u]+(dc if hit else -ds)))
    return y
def stats(y):
    has=y.any(1); yf=y.ravel().astype(float); ni=np.bincount(C.ravel(),minlength=NI); ki=np.bincount(C.ravel(),weights=yf,minlength=NI); ok=ni>=100; r=ki[ok]/ni[ok]
    item=float(r.var()-np.mean(r*(1-r)/ni[ok])); corr=float(np.corrcoef(r,np.log(ni[ok]))[0,1])
    o=np.lexsort((ets,eu)); prev=np.full(len(has),-1); same=eu[o][1:]==eu[o[:-1]]; prev[o[1:][same]]=has[o[:-1]][same].astype(int)
    persist=float(has[prev==1].mean()-has[prev==0].mean())
    return dict(has=float(has.mean()),empty=float(has[Lev==0].mean()),item=item,corr=corr,persist=persist)
print('dc\tds\tlam\tstate_shift\thas\tempty\titem\tcorr\tpersist')
for dc,ds,lam in [(2,.2,.1),(2,.2,.2),(2,.2,.3),(1,.1,.2),(3,.3,.2)]:
    lo,hi=-1.0,3.0; best=None
    for _ in range(4):
        s=(lo+hi)/2; h=stats(state_sample(dc,ds,lam,s))['has']
        if best is None or abs(h-TGT)<best[0]: best=(abs(h-TGT),s)
        if h>TGT: lo=s
        else: hi=s
    s=best[1]; st=stats(state_sample(dc,ds,lam,s))
    print(f'{dc}\t{ds}\t{lam}\t{s:.3f}\t'+'\t'.join(f'{st[k]:.4f}' if k!='item' else f'{st[k]:.6f}' for k in ('has','empty','item','corr','persist')))
print('real\t\t\t\t0.629\t0.429\t0.000158\t0.1445\t0.0852')
print('R136_STATE_DONE')
