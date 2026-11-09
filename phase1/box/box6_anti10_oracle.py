#!/usr/bin/env python3
"""R136: anti-decay Rocchio (tau 10d) vs standard Rocchio on 8 v6q twins: is the R153 anti10 gain a better estimator or a drift mechanism?"""
import sys, numpy as np, multiprocessing as mp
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
 Vt=unit(tr['V'].astype(np.float64)); Vh=unit(tr['Vhat'].astype(np.float64)); Ut=unit(tr['U'].astype(np.float64)); pre=ets<C4
 pc=np.flatnonzero(y[pre].ravel()); pcu=np.repeat(eu[pre],10)[pc]; pci=C[pre].ravel()[pc]; pct=np.repeat(ets[pre],10)[pc]
 hu=np.repeat(eu,np.diff(hoff)); mk=hts<C4
 cu=np.r_[pcu,hu[mk]]; ci=np.r_[pci,hitem[mk]]; ct=np.r_[pct,hts[mk]]
 Ustd=unit(user_sum(cu,ci,Vh)); w=np.exp((C4-ct)/(10*DAY)); Ua=np.zeros((NU,8)); np.add.at(Ua,cu,Vh[ci]*w[:,None]); Ua=unit(Ua)
 bad=np.linalg.norm(Ua,axis=1)<.5; Ua[bad]=unit(np.random.default_rng(9).standard_normal((bad.sum(),8)))
 VE=first_events(eu,ets,C4,C4+DAY); vu=np.repeat(eu[VE],10); vi=C[VE].ravel(); vy=y[VE].ravel().astype(int); event_has=y[VE].any(1).astype(float)
 ein=np.repeat(np.arange(len(VE)),10); cnt=np.bincount(ein); wi=lambda v:v-(np.bincount(ein,weights=v)/cnt)[ein]; em=lambda v:np.bincount(ein,weights=v)/cnt
 h_len=np.repeat(np.diff(hoff)[VE],10)
 taste={'true':np.einsum('nd,nd->n',Ut[vu],Vt[vi]),'std':np.einsum('nd,nd->n',Ustd[vu],Vh[vi]),'anti':np.einsum('nd,nd->n',Ua[vu],Vh[vi])}
 # observed features
 iclk=np.bincount(pci,minlength=NI); ilast=np.full(NI,-1,np.int64); np.maximum.at(ilast,pci,pct)
 h=np.log1p(np.maximum((C4-ilast[vi])/3600.0,0)); n_ev=np.bincount(eu[pre],minlength=NU); hc=np.bincount(eu[pre],weights=y[pre].any(1),minlength=NU); rate=(hc+5*hc.mean())/(n_ev+5)
 u_lev=np.log1p(n_ev)[vu]; u_hc=rate[vu]; i_clk=np.log1p(iclk)[vi]
 gA={'taste_r25_x_i_lclk_W':.025,'taste_r25_x_u_lev_W':.0175,'i_lastclk_x_i_lastclk_E':-.015,'taste_r25_x_u_hc_E':-.015,'taste_b14_x_h_len_W':.005}
 out={}
 for nm,t in taste.items():
  terms={'taste_r25_x_i_lclk_W':wi(t*h),'taste_r25_x_u_lev_W':wi(t*u_lev),'i_lastclk_x_i_lastclk_E':h,'taste_r25_x_u_hc_E':t*u_hc,'taste_b14_x_h_len_W':wi(t*h_len)}
  x=sum(g*std(terms[k]) for k,g in gA.items())
  out[f'gA5_{nm}']=auc(x,vy)
  out[f'tb14max_{nm}']=auc(em(t),event_has)
  pop=np.bincount(C[pre].ravel(),minlength=NI)[vi].astype(float)
  out[f'pt3s2_{nm}']=auc(std(pop**3*t**2),vy)
  out[f's2pt_{nm}']=auc(std(pop*t),vy)
 return out
if __name__=='__main__':
 with mp.get_context('fork').Pool(8) as P: res=P.map(one,DS)
 keys=[k for k in res[0] if k.endswith('_true')]
 print('component\ttrue\tstd\tanti\tanti-std')
 for k in keys:
  b=k[:-5]; tv=np.mean([r[k] for r in res]); sv=np.mean([r[b+'_std'] for r in res]); av=np.mean([r[b+'_anti'] for r in res])
  print(f'{b}\t{tv:.4f}\t{sv:.4f}\t{av:.4f}\t{av-sv:+.4f}')
 print('ANTI10_ORACLE_DONE')
