#!/usr/bin/env python3
"""box6: per-day stability of the lean-3 components on the real B176 val base (the right falsification test)."""
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
Z=np.load('adx/pool_rg/pool_r6_rg.npz'); y=Z['y_va'].astype(int); vri=Z['va_rowidx']
T=np.load('data/train.npz'); ets=T['e_ts'][T['r_ev'][vri]]; C4=1737676800; DAY=86400; day=np.clip((ets-C4)//DAY,0,2)
base=np.load('box/work/b176/box3_B176_va.npy').astype(np.float64).ravel()
comps={
 'i_age_x_h_len_W':np.load('box/work/b176/box1_gA_i_age_x_h_len_W_va.npy').astype(np.float64).ravel(),
 'i_limp_x_i_ctr_W':np.load('box/work/b176/box1_gA_i_limp_x_i_ctr_W_va.npy').astype(np.float64).ravel(),
 'i_age_x_h_len_E':np.load('box/work/b176/box1_gA2_T3_i_age_x_h_len_E_va.npy').astype(np.float64).ravel(),
}
rng=np.random.default_rng(0); E=len(y)//10; halves=[]
for _ in range(2):
 h=np.repeat(rng.random(E)<0.5,10); halves += [h,~h]
GRID=np.round(np.arange(-.05,.0501,.005),4)
print('component\tday0\tday1\tday2\tmean_g\tsigns')
for name,x in comps.items():
 ds=[]; gs=[]
 for d in range(3):
  dd=[]
  for h in range(4):
   tr=halves[h]; te=~tr; g=max(GRID,key=lambda v:AUC(y[tr],base[tr]+v*x[tr])); idx=te&(day==d)
   dd.append(AUC(y[idx],base[idx]+g*x[idx])-AUC(y[idx],base[idx])); gs.append(g)
  ds.append(float(np.mean(dd)))
 print(name+'\t'+'\t'.join(f'{v*1e5:+.1f}e-5' for v in ds)+f'\t{np.mean(gs):+.3f}\t'+''.join('+' if v>0 else '-' for v in ds))
print('PERDAY_DONE')
