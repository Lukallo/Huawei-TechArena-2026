#!/usr/bin/env python3
"""box6 R136 systematic click-side grid: quality QS x QRHO x empty outside, c0 re-centered to has-click .629."""
import json, itertools
import numpy as np
W='/home/dcvetkovic/work/perftest/box6_jobs/r6/work_c4/twin3'
tw=np.load(f'{W}/twin.npz'); tm=np.load(f'{W}/train.npz'); tr=np.load(f'{W}/truth.npz',allow_pickle=True)
P=json.loads(str(tr['params'])); C=tw['C']; rep=tw['rep']; Lev=tw['Lev']; eu=tm['e_user'].astype(np.int64); ets=tm['e_ts'].astype(np.int64)
U,V,LPI,E,G,lab,mg,ZU=(tr[k] for k in ('U','V','LPI','E','G','lab','mg','ZU')); NI=50000
z=(P['beta']*np.einsum('nd,nkd->nk',U[eu],V[C]) + P['a']*LPI[eu[:,None],lab[C]]
   + P['b']*np.einsum('nd,nkd->nk',E[eu],G[C]-mg[lab[C]]) + P['gamma']*rep.astype(np.float64)).astype(np.float64)
cu=(P['c0']+P['sigma']*ZU[eu]).astype(np.float64)
imp=np.log1p(np.bincount(C.ravel(),minlength=NI).astype(float)); imp=(imp-imp.mean())/imp.std()
qn=np.random.default_rng(12).standard_normal(NI)
TGT=dict(has=.629016,empty=.429144,item=0.00015765661831895137,corr=.1445,persist=.085241)
def sample(zr,cr,seed=7):
    mx=np.maximum(zr.max(1),cr); ez=np.exp(zr-mx[:,None]); den=ez.sum(1)+np.exp(cr-mx); p=ez/den[:,None]; u=np.random.default_rng(seed).random(len(p)); c=np.cumsum(p,1); k=(c<u[:,None]).sum(1); y=np.zeros_like(zr,dtype=np.int8); h=k<10; y[np.arange(len(k))[h],k[h]]=1; return y
def stats(y):
    has=y.any(1); yf=y.ravel().astype(float); ni=np.bincount(C.ravel(),minlength=NI); ki=np.bincount(C.ravel(),weights=yf,minlength=NI); ok=ni>=100; r=ki[ok]/ni[ok]
    item=float(r.var()-np.mean(r*(1-r)/ni[ok])); corr=float(np.corrcoef(r,np.log(ni[ok]))[0,1])
    o=np.lexsort((ets,eu)); prev=np.full(len(has),-1); same=eu[o][1:]==eu[o[:-1]]; prev[o[1:][same]]=has[o[:-1]][same].astype(int)
    persist=float(has[prev==1].mean()-has[prev==0].mean())
    return dict(has=float(has.mean()),empty=float(has[Lev==0].mean()),item=item,corr=corr,persist=persist)
def calib(zq,base):
    lo,hi=-0.5,0.5; best=None
    for _ in range(7):
        s=(lo+hi)/2; h=stats(sample(zq,base+s))['has']
        if best is None or abs(h-TGT['has'])<best[0]: best=(abs(h-TGT['has']),s,h)
        if h>TGT['has']: lo=s
        else: hi=s
    s=best[1]; st=stats(sample(zq,base+s)); st['s']=s; return st
rows=[]
for QS,QRHO,EM in itertools.product([.20,.22,.24],[.10,.15,.20],[.55,.60,.65]):
    q=(QS*(QRHO*imp+np.sqrt(1-QRHO**2)*qn))[C]
    st=calib(z+q,cu+EM*(Lev==0))
    err=abs(st['empty']-TGT['empty'])/.02 + abs(st['item']-TGT['item'])/5e-5 + abs(st['corr']-TGT['corr'])/.03
    rows.append(dict(QS=QS,QRHO=QRHO,empty_out=EM,s=round(st['s'],3),has=round(st['has'],4),empty=round(st['empty'],4),item=round(st['item'],6),corr=round(st['corr'],4),persist=round(st['persist'],4),err=round(err,2)))
rows=sorted(rows,key=lambda r:r['err'])
print('QS\tQRHO\tempty\tc0_shift\thas\tempty_has\titem_excess\tcorr_imp\tpersist\terr')
for r in rows[:15]: print('\t'.join(str(r[k]) for k in ['QS','QRHO','empty_out','s','has','empty','item','corr','persist','err']))
print('real\t\t\t\t0.629\t0.429\t0.000158\t0.1445\t0.0852\t')
import pandas as pd; pd.DataFrame(rows).to_csv('research_notes/2026-11-04_box6_r136_grid2.tsv',sep='\t',index=False)
print('R136_GRID_DONE')
