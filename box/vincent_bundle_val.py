import sys; sys.path.insert(0,'box'); import numpy as np
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
y=G.y; C='vin/comp'
def z(p):
    a=np.load(p).astype(float).ravel(); a=(a-a.mean())/a.std(); lo,hi=np.percentile(a,[0.1,99.9]); return np.clip(a,lo,hi)
comp={'gA5':(0.0375,f'{C}/box1c_gA5comp_dm_va.npy'),'tb14max':(0.0175,f'{C}/box2_gE_tb14max_va.npy'),'limpctr':(0.01625,f'{C}/box1c_gA_i_limp_x_i_ctr_W_va.npy'),
      'anti10':(0.01875,f'{C}/box1c_anti10_add_va.npy'),'cdm':(-0.0125,f'{C}/jules_cdm_va.npy')}
Zc={k:z(p) for k,(g,p) in comp.items()}
f24=np.load(f'{C}/fm_f24_va.npy').astype(float).ravel(); jb=np.load(f'{C}/magpie_f24jb015bu03_va.npy').astype(float).ravel()
b5=G.base_of('vin/dl/box2_PROBE_P5_va.npy')
rest=sum(g*Zc[k] for k,(g,_) in comp.items())
arms={'staged (swap + rest)':b5-0.07*f24+0.085*jb+rest,'no swap (f24 kept) + rest':b5+rest,'swap only':b5-0.07*f24+0.085*jb}
for k in comp: arms[f'no swap, drop {k}']=b5+rest-comp[k][0]*Zc[k]
for nm,s in arms.items():
    ds=np.array([AUC(y[~tr],s[~tr])-AUC(y[~tr],b5[~tr]) for tr in G.SPL]); P,q=G.boot(s,b5,B=300)
    print('%-28s fixed-g vs P5: halves [%s]e-6 mean %+.6f | full-val %+.6f boot P %.3f'%(nm,' '.join('%.0f'%(x*1e6) for x in ds),ds.mean(),AUC(y,s)-AUC(y,b5),P),flush=True)
print('--- d6-robust subsets (no swap)')
for keep in (['limpctr','anti10','cdm'],['limpctr','anti10','cdm','tb14max'],['limpctr','anti10','cdm','tb14max','gA5']):
    s=b5+sum(comp[k][0]*Zc[k] for k in keep); ds=np.array([AUC(y[~tr],s[~tr])-AUC(y[~tr],b5[~tr]) for tr in G.SPL]); P,q=G.boot(s,b5,B=300)
    print('%-40s halves [%s]e-6 mean %+.6f P %.3f'%('+'.join(keep),' '.join('%.0f'%(x*1e6) for x in ds),ds.mean(),P),flush=True)
s=b5+sum(comp[k][0]*Zc[k] for k in ['limpctr','anti10','cdm','tb14max'])+0.5*comp['gA5'][0]*Zc['gA5']; ds=np.array([AUC(y[~tr],s[~tr])-AUC(y[~tr],b5[~tr]) for tr in G.SPL])
print('no swap, gA5 half                        halves [%s]e-6 mean %+.6f'%(' '.join('%.0f'%(x*1e6) for x in ds),ds.mean()))
