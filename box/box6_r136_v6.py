#!/usr/bin/env python3
"""box6 R136 v6 click-side: quality + empty outside + engagement state on twin-v3 slates."""
import json
import numpy as np
from scipy.special import logsumexp

W='/home/dcvetkovic/work/perftest/box6_jobs/r6/work_c4/twin3'
tw=np.load(f'{W}/twin.npz'); tm=np.load(f'{W}/train.npz'); tr=np.load(f'{W}/truth.npz',allow_pickle=True)
P=json.loads(str(tr['params'])); C=tw['C']; rep=tw['rep']; Lev=tw['Lev']; eu=tm['e_user'].astype(np.int64); ets=tm['e_ts'].astype(np.int64)
U,V,LPI,E,G,lab,mg,ZU=(tr[k] for k in ('U','V','LPI','E','G','lab','mg','ZU'))
NI=50000; NU=54456
z=(P['beta']*np.einsum('nd,nkd->nk',U[eu],V[C]) + P['a']*LPI[eu[:,None],lab[C]]
   + P['b']*np.einsum('nd,nkd->nk',E[eu],G[C]-mg[lab[C]]) + P['gamma']*rep.astype(np.float64)).astype(np.float64)
cu=(P['c0']+P['sigma']*ZU[eu]).astype(np.float64)
warm=np.bincount(tw['Wu'],minlength=NU)
imp=np.log1p(np.bincount(C.ravel(),minlength=NI).astype(float)); imp=(imp-imp.mean())/imp.std()
rng=np.random.default_rng(12); qn=rng.standard_normal(NI)
R={'has':.629016,'empty':.429144,'repeat':.293104,'item':0.00015765661831895137,'persist':.08524113523507304}
def stats(y):
    has=y.any(1); yf=y.ravel().astype(float); ni=np.bincount(C.ravel(),minlength=NI); ki=np.bincount(C.ravel(),weights=yf,minlength=NI); ok=ni>=100; r=ki[ok]/ni[ok]
    item=float(r.var()-np.mean(r*(1-r)/ni[ok]))
    o=np.lexsort((ets,eu)); prev=np.full(len(has),-1); same=eu[o][1:]==eu[o][:-1]; prev[o[1:][same]]=has[o[:-1]][same].astype(int)
    persist=float(has[prev==1].mean()-has[prev==0].mean())
    return dict(has=float(has.mean()),empty=float(has[Lev==0].mean()),repeat=float(y[rep].mean()),item=item,persist=persist)
def sample(zr,cur):
    mx=np.maximum(zr.max(1),cur); ez=np.exp(zr-mx[:,None]); den=ez.sum(1)+np.exp(cur-mx); p=ez/den[:,None]; u=np.random.default_rng(7).random(len(p)); c=np.cumsum(p,1); k=(c<u[:,None]).sum(1); y=np.zeros_like(zr,dtype=np.int8); h=k<10; y[np.arange(len(k))[h],k[h]]=1; return y
def state_sample(zr,cur,dc,ds,lam,seed=7):
    y=np.zeros_like(zr,dtype=np.int8); e=np.minimum(warm*dc,5.0).astype(float); rr=np.random.default_rng(seed)
    order=np.lexsort((ets,eu))
    for i in order:
        u=eu[i]; cu_e=cur[i]-lam*e[u]; mx=max(zr[i].max(),cu_e); ez=np.exp(zr[i]-mx); den=ez.sum()+np.exp(cu_e-mx); p=ez/den
        r=rr.random(); k=int(np.searchsorted(np.cumsum(p),r)); hit=k<10
        if hit: y[i,k]=1
        e[u]=min(5.0,max(0.0,e[u]+(dc if hit else -ds)))
    return y
empt=(0.6*(Lev==0))
q18=(0.18*(0.4*imp+np.sqrt(1-0.4**2)*qn))[C]
zq=z+q18
rows=[]
rows.append(('base',stats(sample(z,cu))))
rows.append(('empty+0.6',stats(sample(z,cu+empt))))
rows.append(('quality QS.18 QRHO.4',stats(sample(zq,cu))))
rows.append(('empty+quality',stats(sample(zq,cu+empt))))
for dc,ds,lam in [(1,.1,1.0),(2,.2,1.0),(2,.2,0.5),(3,.3,1.0)]:
    rows.append((f'q+empty+state dc{dc} ds{ds} lam{lam}',stats(state_sample(zq,cu+empt,dc,ds,lam))))
print('variant\thas\tempty\trepeat\titem_excess\tpersist')
print('real\t'+'\t'.join(f'{R[k]:.6f}' for k in ('has','empty','repeat','item','persist')))
for n,s in rows: print(n+'\t'+'\t'.join(f'{s[k]:.6f}' for k in ('has','empty','repeat','item','persist')))
print('R136_V6_DONE')
