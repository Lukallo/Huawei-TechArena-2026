#!/usr/bin/env python3
"""box6 R136 oracle: true vs estimated B176 components on the twin v6 state (lam .125), s33."""
import os, sys, json, numpy as np
sys.path.insert(0,'box')
from mg_c4_twin3_common import C4, DAY, NU, NI, unit, user_sum, rep_flags, first_events
D=os.environ.get('D','box/work/twin6s_s33')
T=np.load(f'{D}/train.npz'); Z=np.load(f'{D}/twin.npz'); tr=np.load(f'{D}/truth.npz',allow_pickle=True)
o=np.argsort(T['r_ev'],kind='stable'); C=T['r_item'][o].reshape(-1,10).astype(np.int64); y=T['r_click'][o].reshape(-1,10).astype(bool)
eu=T['e_user'].astype(np.int64); ets=T['e_ts'].astype(np.int64); hoff=T['h_off']; hitem=T['h_item'].astype(np.int64); hts=T['h_ts'].astype(np.int64)
Vt=unit(tr['V'].astype(np.float64)); Vh=unit(tr['Vhat'].astype(np.float64)); Ut=unit(tr['U'].astype(np.float64))
# estimated U: Rocchio over twin clicks < C4 with Vhat
pre=ets<C4; cu=np.repeat(eu[pre],10)[y[pre].ravel()]; ci=C[pre].ravel()[y[pre].ravel()]
hu=np.repeat(eu,np.diff(hoff)); mk=hts<C4; cu=np.r_[cu,hu[mk]]; ci=np.r_[ci,hitem[mk]]
key=np.unique(cu*NI+ci); Ue=unit(user_sum(key//NI,key%NI,Vh)); # users with no clicks -> random unit
bad=np.linalg.norm(Ue,axis=1)<.5; rng=np.random.default_rng(3); Ue[bad]=unit(rng.standard_normal((bad.sum(),8)))
VE=first_events(eu,ets,C4,C4+DAY); vu=np.repeat(eu[VE],10); vi=C[VE].ravel(); vy=y[VE].ravel().astype(int)
tt=np.einsum('nd,nd->n',Ut[vu],Vt[vi]); te=np.einsum('nd,nd->n',Ue[vu],Vh[vi])
# observed event features < C4
ev_click=y[pre].any(1); n_ev=np.bincount(eu[pre],minlength=NU); n_hc=np.bincount(eu[pre],weights=ev_click,minlength=NU)
rate=(n_hc+5*(n_hc.sum()/max(n_ev.sum(),1)))/(n_ev+5)
# item last click recency/count, pop/imps < C4
pc=np.flatnonzero(y[pre].ravel()); pcl=C[pre].ravel()[pc]; pcu=np.repeat(eu[pre],10)[pc]
i_last=np.full(NI,-1,np.int64); np.maximum.at(i_last,pcl,ets[pre][np.repeat(np.arange(pre.sum()),10)[pc]] if False else np.repeat(ets[pre],10)[pc])
i_clk=np.bincount(C[pre].ravel()[y[pre].ravel()],minlength=NI)
h_len=np.repeat(np.diff(hoff)[VE],10); vrep,_=rep_flags(C,hoff,hitem); vrep=vrep[VE].ravel().astype(float)
h=np.log1p(np.maximum((C4-i_last[vi])/3600.0,0))  # item recency feature
# event-level/within helpers
ein=np.repeat(np.arange(len(VE)),10); cnt=np.bincount(ein)
def wi(v): return v-(np.bincount(ein,weights=v)/cnt)[ein]
def auc(sc,yy):
    o=np.argsort(sc); yy=yy[o]; n1=yy.sum(); n0=len(yy)-n1
    if n1==0 or n0==0: return float('nan')
    r=np.arange(1,len(yy)+1); return float((r[yy==1].sum()-n1*(n1+1)/2)/(n1*n0))
# t_b14_max event-level
event_has=y[VE].any(1).astype(float)
for name, t in [('tb14max',tt),('tb14max_est',te)]:
    em=np.bincount(ein,weights=t)/cnt
    print(f'{name}\tAUC_event\t{auc(em,event_has)}')
# ixnact = (log1p(user distinct clicks) - mean) * taste, within; observed activity same
act=np.log1p(np.bincount(key//NI,minlength=NU))[vu]; act=act-act.mean()
for name,t in [('ixnact_true',tt),('ixnact_est',te)]:
    x=act*t; x=wi(x); print(f'{name}\tAUC_row\t{auc(x,vy)}')
# gA5 interactions (weights from box3_bundle)
u_lev=np.log1p(n_ev)[vu]; u_hc=rate[vu]; i_lclk=np.log1p(i_clk)[vi]
terms_true={'taste_r25_x_i_lclk_W':wi(tt*h),'taste_r25_x_u_lev_W':wi(tt*u_lev),'i_lastclk_x_i_lastclk_E':h,'taste_r25_x_u_hc_E':tt*u_hc,'taste_b14_x_h_len_W':wi(tt*h_len)}
terms_est ={'taste_r25_x_i_lclk_W':wi(te*h),'taste_r25_x_u_lev_W':wi(te*u_lev),'i_lastclk_x_i_lastclk_E':h,'taste_r25_x_u_hc_E':te*u_hc,'taste_b14_x_h_len_W':wi(te*h_len)}
gA={'taste_r25_x_i_lclk_W':.025,'taste_r25_x_u_lev_W':.0175,'i_lastclk_x_i_lastclk_E':-.015,'taste_r25_x_u_hc_E':-.015,'taste_b14_x_h_len_W':.005}
def std(v): return (v-v.mean())/(v.std()+1e-12)
xt=sum(g*std(terms_true[k]) for k,g in gA.items()); xe=sum(g*std(terms_est[k]) for k,g in gA.items())
print(f'gA5_true\tAUC_row\t{auc(xt,vy)}'); print(f'gA5_est\tAUC_row\t{auc(xe,vy)}')
print('ORACLE_DONE')
