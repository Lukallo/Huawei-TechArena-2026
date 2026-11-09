#!/usr/bin/env python3
"""R166 box6 kitchen-sink GBDT member: K24 pipeline features (141) + expo/G6/L14 union (156) = 297 cols.
ARM=A: rg_params (lr .03, 1200 rounds); ARM=B: 2x rounds, half lr (lr .015, 2400). One seed per process.
  ARM=A SEED=0 NT=10 python box/box6_r166_lgb.py val|d6
Saves box/work/r166/gbdt_<arm>_seed<s>_<mode>.npy (rows = cache Rva/Rva_d6 order)."""
import os, sys, time, json, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score as AUC
t0=time.time(); log=lambda *a: print(f'[{time.time()-t0:5.0f}s]',*a,flush=True)
MODE=sys.argv[1]; ARM=os.environ.get('ARM','A'); SEED=int(os.environ.get('SEED',0)); NT=int(os.environ.get('NT',10))
D=os.environ.get('D','box/work/i2c_r18g'); O=os.environ.get('O','box/work/osp_r10'); OUT='box/work/r166'
if MODE=='val': pre='v_'; Etr=np.load(f'{O}/mx_a_tr.npy',mmap_mode='r'); Eva=np.load(f'{O}/mx_a_va.npy',mmap_mode='r')
else:
    D=os.environ.get('D6','box/work/i2c_r18g_d6'); pre='d6_'
    Etr=np.load(f'{O}/mx_a_d6tr.npy',mmap_mode='r'); Eva=np.load(f'{O}/mx_a_d6va.npy',mmap_mode='r')
Xtr=np.load(f'{D}/{pre}Xtr.npy',mmap_mode='r'); Xva=np.load(f'{D}/{pre}Xva.npy',mmap_mode='r')
ytr=np.load(f'{D}/{pre}ytr.npy'); yva=np.load(f'{D}/{pre}yva.npy')
log('shapes',Xtr.shape,Etr.shape,Xva.shape,Eva.shape)
n=Xtr.shape[1]+Etr.shape[1]
X=np.empty((len(ytr),n),np.float32)
for s in range(0,len(ytr),400000):
    e=min(s+400000,len(ytr)); X[s:e,:Xtr.shape[1]]=Xtr[s:e]; X[s:e,Xtr.shape[1]:]=Etr[s:e]
Xv=np.empty((len(yva),n),np.float32)
for s in range(0,len(yva),400000):
    e=min(s+400000,len(yva)); Xv[s:e,:Xva.shape[1]]=Xva[s:e]; Xv[s:e,Xva.shape[1]:]=Eva[s:e]
P=json.load(open('box/rg_params.json')); P.pop('_rounds',None); P.pop('_seed_keys',None)
rounds=1200 if ARM=='A' else 2400
if ARM=='B': P['learning_rate']=float(P['learning_rate'])/2
P.update(num_threads=NT, verbose=-1, seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED)
log('params',{k:v for k,v in P.items() if k not in ('num_threads',)},'rounds',rounds)
dtr=lgb.Dataset(X,ytr,params={'feature_pre_filter':False},free_raw_data=False)
m=lgb.train(P,dtr,rounds)
p=m.predict(Xv)
log('val AUC %.6f'%AUC(yva,p))
np.save(f'{OUT}/gbdt_{ARM}_seed{SEED}_{MODE}.npy',p.astype(np.float32))
log('saved',f'{OUT}/gbdt_{ARM}_seed{SEED}_{MODE}.npy')
