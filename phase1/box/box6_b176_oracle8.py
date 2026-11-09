#!/usr/bin/env python3
"""box6 R136: oracle for lean-3 / pt3s2 / bu03 on 8 calibrated v6q twins (8 workers)."""
import os, sys, json, multiprocessing as mp
import numpy as np
sys.path.insert(0,'box')
from mg_c4_twin3_common import C4, DAY, NU, NI, unit, user_sum, rep_flags, first_events
DS=['box/work/twin6q']+[f'box/work/twin6q_s{s}' for s in (7,8,9,18,19,20,21)]

def auc(sc,yy):
    o=np.argsort(sc); yy=yy[o].astype(float); n1=yy.sum(); n0=len(yy)-n1
    if n1==0 or n0==0: return float('nan')
    r=np.arange(1,len(yy)+1); return float((r[yy==1].sum()-n1*(n1+1)/2)/(n1*n0))
def std(v): return (v-v.mean())/(v.std()+1e-12)

def one(D):
    T=np.load(f'{D}/train.npz'); Z=np.load(f'{D}/twin.npz'); tr=np.load(f'{D}/truth.npz',allow_pickle=True)
    o=np.argsort(T['r_ev'],kind='stable'); C=T['r_item'][o].reshape(-1,10).astype(np.int64); y=T['r_click'][o].reshape(-1,10).astype(bool)
    eu=T['e_user'].astype(np.int64); ets=T['e_ts'].astype(np.int64); hoff=T['h_off']; hitem=T['h_item'].astype(np.int64); hts=T['h_ts'].astype(np.int64)
    p=Z['p'].astype(np.float64); Vt=unit(tr['V'].astype(np.float64)); Vh=unit(tr['Vhat'].astype(np.float64)); Ut=unit(tr['U'].astype(np.float64))
    pre=ets<C4
    # U estimate: Rocchio over clicks < C4 with Vhat
    pc=np.flatnonzero(y[pre].ravel()); pcu=np.repeat(eu[pre],10)[pc]; pci=C[pre].ravel()[pc]
    hu=np.repeat(eu,np.diff(hoff)); mk=hts<C4; cu=np.r_[pcu,hu[mk]]; ci=np.r_[pci,hitem[mk]]
    key=np.unique(cu*NI+ci); Ue=unit(user_sum(key//NI,key%NI,Vh)); bad=np.linalg.norm(Ue,axis=1)<.5
    Ue[bad]=unit(np.random.default_rng(5).standard_normal((bad.sum(),8)))
    # past item rates: true p vs observed y
    cp=C[pre].ravel(); yp=y[pre].ravel(); pp=p[pre].ravel(); ii=np.bincount(cp,minlength=NI)
    tclk=np.bincount(cp,weights=pp,minlength=NI); oclk=np.bincount(cp,weights=yp,minlength=NI)
    gt=tclk.sum()/max(ii.sum(),1); go=oclk.sum()/max(ii.sum(),1)
    ctr_t=(tclk+20*gt)/(ii+20); ctr_o=(oclk+20*go)/(ii+20)
    first=np.full(NI,np.iinfo(np.int64).max); np.minimum.at(first,cp,ets[pre][np.repeat(np.arange(pre.sum()),10)])
    age=np.where(first<np.iinfo(np.int64).max,(C4-first)/3600.0,0.0); limp=np.log1p(ii)
    # val events and rows
    VE=first_events(eu,ets,C4,C4+DAY); vu=np.repeat(eu[VE],10); vi=C[VE].ravel(); vy=y[VE].ravel().astype(int); event_has=y[VE].any(1).astype(float)
    ein=np.repeat(np.arange(len(VE)),10); cnt=np.bincount(ein)
    wi=lambda v: v-(np.bincount(ein,weights=v)/cnt)[ein]
    em=lambda v: np.bincount(ein,weights=v)/cnt
    hlen=np.repeat(np.diff(hoff)[VE],10)
    taste_t=np.einsum('nd,nd->n',Ut[vu],Vt[vi]); taste_e=np.einsum('nd,nd->n',Ue[vu],Vh[vi])
    # lean-3
    age_r=age[vi]; limp_r=limp[vi]; ctr_t_r=ctr_t[vi]; ctr_o_r=ctr_o[vi]
    out={}
    out['i_age_x_h_len_W']=auc(wi(age_r*hlen),vy)                     # observable; true=est
    out['i_age_x_h_len_E']=auc(em(age_r*hlen),event_has)             # observable
    out['i_limp_x_i_ctr_W_true']=auc(wi(limp_r*ctr_t_r),vy)
    out['i_limp_x_i_ctr_W_est']=auc(wi(limp_r*ctr_o_r),vy)
    # pt3s2 (pop^3 * taste^2, row; row-level or event-level)
    pop=ii[vi].astype(float)
    out['pt3s2_true']=auc(std(pop**3*taste_t**2),vy); out['pt3s2_est']=auc(std(pop**3*taste_e**2),vy)
    out['s2pt_true']=auc(std(pop*taste_t),vy); out['s2pt_est']=auc(std(pop*taste_e),vy)
    # bu03: per-user evidence x taste (true has-click from p; observed)
    ph=y[pre].any(1).astype(float); pt=p[pre].sum(1)>0  # event-level has (p>0 always); use mean p as true rate
    nev=np.bincount(eu[pre],minlength=NU).astype(float); n_true=np.bincount(eu[pre],weights=p[pre].mean(1),minlength=NU); n_obs=np.bincount(eu[pre],weights=ph,minlength=NU)
    g=ph.mean(); u_t=(n_true+5*g)/(nev+5); u_o=(n_obs+5*g)/(nev+5)
    out['bu03_true']=auc(std(u_t[vu]*taste_t),vy); out['bu03_est']=auc(std(u_o[vu]*taste_e),vy)
    return out,len(VE)

if __name__=='__main__':
    with mp.get_context('fork').Pool(8) as P: res=P.map(one,DS)
    keys=list(res[0][0]); print('component\tmean_true\tmean_est\tgain\tper_seed_gain_sign')
    for k in keys:
        vals=np.array([r[0][k] for r in res],float)
        if k.endswith('_true'):
            base=k[:-5]; est=np.array([r[0][base+'_est'] for r in res],float)
            print(f'{base}\t{np.nanmean(vals):.4f}\t{np.nanmean(est):.4f}\t{np.nanmean(vals-est):+.4f}\t{int((vals>est).sum())}/8')
        elif k.endswith('_est'): continue
        else:
            print(f'{k}\t{np.nanmean(vals):.4f}\t-\t-\t-')
    print('R136_ORACLE8_DONE')
