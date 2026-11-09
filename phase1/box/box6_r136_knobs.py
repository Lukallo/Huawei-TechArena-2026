#!/usr/bin/env python3
"""box6 R136 first knob table: resample choices on twin-v3 slates under outside-utility variants."""
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata

W='/home/dcvetkovic/work/perftest/box6_jobs/r6/work_c4/twin3'
tw=np.load(f'{W}/twin.npz'); tm=np.load(f'{W}/train.npz'); tr=np.load(f'{W}/truth.npz',allow_pickle=True)
P=json.loads(str(tr['params'])); C=tw['C']; rep=tw['rep']; Lev=tw['Lev']; eu=tm['e_user'].astype(np.int64); ets=tm['e_ts'].astype(np.int64)
U,V,LPI,E,G,lab,mg,ZU=(tr[k] for k in ('U','V','LPI','E','G','lab','mg','ZU'))
z=(P['beta']*np.einsum('nd,nkd->nk',U[eu],V[C]) + P['a']*LPI[eu[:,None],lab[C]]
   + P['b']*np.einsum('nd,nkd->nk',E[eu],G[C]-mg[lab[C]]) + P['gamma']*rep.astype(np.float64)).astype(np.float64)
cu=(P['c0']+P['sigma']*ZU[eu]).astype(np.float64)
R={'has':.629016,'empty':.429144,'repeat':.293104,'item':0.00015765661831895137,'persist':.08524113523507304}
def stats(y,cu_):
    has=y.any(1); yf=y.ravel().astype(float); ni=np.bincount(C.ravel(),minlength=50000); ki=np.bincount(C.ravel(),weights=yf,minlength=50000); ok=ni>=100; r=ki[ok]/ni[ok]
    item=float(r.var()-np.mean(r*(1-r)/ni[ok]))
    o=np.lexsort((ets,eu)); prev=np.full(len(has),-1); same=eu[o][1:]==eu[o][:-1]; prev[o[1:][same]]=has[o[:-1]][same].astype(int)
    persist=float(has[prev==1].mean()-has[prev==0].mean())
    return dict(has=float(has.mean()),empty=float(has[Lev==0].mean()),repeat=float(y[rep].mean()),item=item,persist=persist)
def sample(cu_):
    mx=np.maximum(z.max(1),cu_); ez=np.exp(z-mx[:,None]); den=ez.sum(1)+np.exp(cu_-mx); p=ez/den[:,None]; u=np.random.default_rng(7).random(len(p)); c=np.cumsum(p,1); k=(c<u[:,None]).sum(1); y=np.zeros_like(z,dtype=np.int8); hit=k<10; y[np.arange(len(k))[hit],k[hit]]=1; return y
rng=np.random.default_rng(1)
rows=[]
for name,cu_ in [('base',cu),('empty+0.7',cu+0.7*(Lev==0)),('empty+1.0',cu+1.0*(Lev==0))]:
    rows.append((name,stats(sample(cu_),cu_)))
for sign in (1,-1):
    for kind in ('max','lse'):
        for k in (.1,.25,.5,1.0):
            s = z.max(1) if kind=='max' else logsumexp(z,axis=1)
            rows.append((f'cu {sign:+g}{k:g}*{kind}(z)',stats(sample(cu+sign*k*s),cu+sign*k*s)))
print('variant\thas\tempty\trepeat\titem_excess\tpersist')
print('real\t'+'\t'.join(f'{R[k]:.6f}' for k in ('has','empty','repeat','item','persist')))
for n,s in rows: print(n+'\t'+'\t'.join(f'{s[k]:.6f}' for k in ('has','empty','repeat','item','persist')))
print('R136_KNOBS_DONE')
