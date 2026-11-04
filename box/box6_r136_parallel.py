#!/usr/bin/env python3
"""box6 R136 parallel knob grid (Marsellus 01:47): ~60 settings, one process each, closest fidelity table."""
import itertools, json, multiprocessing as mp
import numpy as np
W='/home/dcvetkovic/work/perftest/box6_jobs/r6/work_c4/twin3'
tw=np.load(f'{W}/twin.npz'); tm=np.load(f'{W}/train.npz'); tr=np.load(f'{W}/truth.npz',allow_pickle=True)
P=json.loads(str(tr['params'])); C=tw['C']; rep=tw['rep']; Lev=tw['Lev']; eu=tm['e_user'].astype(np.int64); ets=tm['e_ts'].astype(np.int64)
U,V,LPI,E,G,lab,mg,ZU=(tr[k] for k in ('U','V','LPI','E','G','lab','mg','ZU')); NI=50000; NU=54456
z=(P['beta']*np.einsum('nd,nkd->nk',U[eu],V[C]) + P['a']*LPI[eu[:,None],lab[C]]
   + P['b']*np.einsum('nd,nkd->nk',E[eu],G[C]-mg[lab[C]]) + P['gamma']*rep.astype(np.float64)).astype(np.float64)
cu=(P['c0']+P['sigma']*ZU[eu]).astype(np.float64)
imp=np.log1p(np.bincount(C.ravel(),minlength=NI).astype(float)); imp=(imp-imp.mean())/imp.std(); qn=np.random.default_rng(12).standard_normal(NI)
warm=np.bincount(tw['Wu'],minlength=NU); TGT=dict(has=.629016,empty=.429144,item=.00015765661831895137,corr=.1445,persist=.085241)
SET=[]
for QS,QRHO,EM,ST in itertools.product([.20,.25],[.10,.15,.20],[0.0,.6,.8],['none','lam.1','lam.2']):
    SET.append(dict(QS=QS,QRHO=QRHO,empty=EM,state=ST,choice='mnl'))
for QS,EM in itertools.product([.20,.25],[.6,.8]):
    for ST in ['none','lam.1']:
        SET.append(dict(QS=QS,QRHO=.15,empty=EM,state=ST,choice='prop'))

def p_mnl(zr,cr):
    mx=np.maximum(zr.max(1),cr); ez=np.exp(zr-mx[:,None]); den=ez.sum(1)+np.exp(cr-mx); return ez/den[:,None]
def p_prop(zr,cr):
    w=np.maximum(zr,0.0); w0=np.exp(np.clip(cr,-20,20)); den=w.sum(1)+w0; return w/den[:,None]
def draw(zr,cr,choice,seed):
    p=p_mnl(zr,cr) if choice=='mnl' else p_prop(zr,cr); u=np.random.default_rng(seed).random(len(p)); c=np.cumsum(p,1); k=(c<u[:,None]).sum(1)
    y=np.zeros_like(zr,dtype=np.int8); h=k<10; y[np.arange(len(k))[h],k[h]]=1; return y
def state_draw(zr,cr,lam,seed):
    y=np.zeros_like(zr,dtype=np.int8); e=np.minimum(warm*2.0,5.0).astype(float); rr=np.random.default_rng(seed); order=np.lexsort((ets,eu))
    for i in order:
        u=eu[i]; ce=cr[i]-lam*e[u]; mx=max(zr[i].max(),ce); ez=np.exp(zr[i]-mx); den=ez.sum()+np.exp(ce-mx); p=ez/den
        k=int(np.searchsorted(np.cumsum(p),rr.random())); hit=k<10
        if hit: y[i,k]=1
        e[u]=min(5.0,max(0.0,e[u]+(2.0 if hit else -0.2)))
    return y
def stats(y):
    has=y.any(1); yf=y.ravel().astype(float); ni=np.bincount(C.ravel(),minlength=NI); ki=np.bincount(C.ravel(),weights=yf,minlength=NI); ok=ni>=100; r=ki[ok]/ni[ok]
    item=float(r.var()-np.mean(r*(1-r)/ni[ok])); corr=float(np.corrcoef(r,np.log(ni[ok]))[0,1])
    o=np.lexsort((ets,eu)); prev=np.full(len(has),-1); same=eu[o][1:]==eu[o[:-1]]; prev[o[1:][same]]=has[o[:-1]][same].astype(int)
    persist=float(has[prev==1].mean()-has[prev==0].mean())
    return dict(has=float(has.mean()),empty=float(has[Lev==0].mean()),item=item,corr=corr,persist=persist)
def one(cfg):
    q=(cfg['QS']*(cfg['QRHO']*imp+np.sqrt(1-cfg['QRHO']**2)*qn))[C]; zq=z+q; base=cu+cfg['empty']*(Lev==0)
    lam={'none':0.0,'lam.1':.1,'lam.2':.2}[cfg['state']]
    def ev(s):
        if lam: return state_draw(zq,base+s,lam,seed=7)
        return draw(zq,base+s,cfg['choice'],seed=7)
    lo,hi=-1.0,3.0; best=None
    for _ in range(4):
        s=(lo+hi)/2; h=stats(ev(s))['has']
        if best is None or abs(h-TGT['has'])<best[0]: best=(abs(h-TGT['has']),s)
        if h>TGT['has']: lo=s
        else: hi=s
    st=stats(ev(best[1])); st['empty_shift']=cfg['empty']; st['QS']=cfg['QS']; st['QRHO']=cfg['QRHO']; st['state']=cfg['state']; st['choice']=cfg['choice']; st['s']=best[1]
    st['err']=abs(st['has']-TGT['has'])/.005+abs(st['empty']-TGT['empty'])/.01+abs(st['item']-TGT['item'])/2e-5+abs(st['corr']-TGT['corr'])/.02+abs(st['persist']-TGT['persist'])/.008
    return st
if __name__=='__main__':
    print(f'{len(SET)} settings, pool 60',flush=True)
    with mp.get_context('fork').Pool(60) as pool:
        rows=pool.map(one,SET)
    rows=sorted(rows,key=lambda r:r['err'])
    print('QS\tQRHO\tempty_shift\tstate\tchoice\tshift\thas\tempty_has\titem\tcorr\tpersist\terr')
    for r in rows[:20]:
        print(f"{r['QS']}\t{r['QRHO']}\t{r['empty_shift']}\t{r['state']}\t{r['choice']}\t{r['s']:.3f}\t{r['has']:.4f}\t{r['empty']:.4f}\t{r['item']:.6f}\t{r['corr']:.4f}\t{r['persist']:.4f}\t{r['err']:.2f}")
    print('real\t\t\t\t\t\t0.6290\t0.4291\t0.000158\t0.1445\t0.0852\t')
    import pandas as pd; pd.DataFrame(rows).to_csv('research_notes/2026-11-04_box6_r136_parallel.tsv',sep='\t',index=False)
    print('R136_PARALLEL_DONE')
