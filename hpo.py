#!/usr/bin/env python3
"""Random-search HPO of the GBDT on cached eval-like (v4loo) features, scored on the EVAL-FAITHFUL taste-only
subset (non-repeat events, ~97% of real eval). Backbone init_score from the structural score. Prints baseline
(our hand-tuned params) then the best found. Every trial is saved to $HPO_OUT (default hpo_results.json) as it
finishes; pass that file to the bag with BAG_CFGS=hpo_results.json python pipeline.py final.

The best of many configs scored on the same rows overstates its own gain (winner's curse), so the validation events
are split in half: the config is chosen on one half and its gain is reported on the other."""
import os, json, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)
X=np.load('data/v4loo_Xtr.npy'); y=np.load('data/v4loo_ytr.npy'); Xv=np.load('data/v4loo_Xva.npy'); yv=np.load('data/v4loo_yva.npy')
cols=open('data/v4loo_cols.txt').read().split()
n=(len(y)//10)*10; nv=(len(yv)//10)*10; X,y,Xv,yv=X[:n],y[:n],Xv[:nv],yv[:nv]
ri=cols.index('in_hist_cnt'); nr=~(Xv[:,ri]>0).reshape(-1,10).max(1); nrr=np.repeat(nr,10)  # taste-only rows
half=np.repeat(np.random.default_rng(1).integers(0,2,nv//10)==0,10)  # events: select on half, report on the rest
sel,hold=nrr&half,nrr&~half
def lgt(p): return np.log(np.clip(p,1e-7,1-1e-7)/(1-np.clip(p,1e-7,1-1e-7)))
init_tr=init_va=None
if 'postU_pclick' in cols:
    j=cols.index('postU_pclick'); init_tr=lgt(X[:,j]).astype(np.float64); init_va=lgt(Xv[:,j]).astype(np.float64)
def score(params,n_round):
    d=lgb.Dataset(X,y,init_score=init_tr,params={'feature_pre_filter':False})
    m=lgb.train(dict(params,objective='binary',metric='auc',verbose=-1,num_threads=14),d,n_round)
    p=m.predict(Xv,raw_score=True)+(init_va if init_va is not None else 0)
    return roc_auc_score(yv,p),roc_auc_score(yv[nrr],p[nrr]),roc_auc_score(yv[sel],p[sel]),roc_auc_score(yv[hold],p[hold])
t=time.time()
base=dict(learning_rate=0.03,num_leaves=127,min_data_in_leaf=200,feature_fraction=0.7,bagging_fraction=0.8,bagging_freq=1,lambda_l2=10)
bf,bt,bs,bh=score(base,400); print(f"BASELINE full {bf:.5f}  taste-only {bt:.5f} (select half {bs:.5f}, held-out half {bh:.5f})",flush=True)
best=bs; bestp=None; best_h=bh
OUT=os.environ.get('HPO_OUT','hpo_results.json')
res=dict(baseline=dict(base,n=400,full=bf,taste_only=bt,taste_only_sel=bs,taste_only_hold=bh),best=None,trials=[])
def save():
    with open(OUT,'w') as f: json.dump(res,f,indent=1)
save()
for i in range(int(os.environ.get('HPO_TRIALS',60))):  # seeded: the same trial sequence on every run
    p=dict(learning_rate=float(rng.choice([0.015,0.02,0.03,0.05])),
           num_leaves=int(rng.choice([31,63,127,255,511])),
           min_data_in_leaf=int(rng.choice([100,200,500,1000,2000,4000])),
           feature_fraction=float(rng.choice([0.3,0.4,0.5,0.6,0.7,0.8])),
           bagging_fraction=float(rng.choice([0.6,0.7,0.8,0.9])),bagging_freq=1,
           lambda_l2=float(rng.choice([1,5,10,30,100])),
           min_sum_hessian_in_leaf=float(rng.choice([1e-3,1e-2,0.1,1.0])))
    nr_=int(rng.choice([400,700,1200,2000]))
    f,to,ts_,th=score(p,nr_)
    flag='  <-- best' if ts_>best else ''
    if ts_>best: best=ts_; bestp=dict(p,n=nr_); best_h=th
    res['trials'].append(dict(p,n=nr_,full=f,taste_only=to,taste_only_sel=ts_,taste_only_hold=th))
    res['best']=bestp; res['best_held_out_gain']=best_h-bh; save()
    print(f"[{i:2d}] to {to:.5f} (sel {ts_:.5f} held-out {th:.5f}) full {f:.5f} nl{p['num_leaves']} md{p['min_data_in_leaf']} ff{p['feature_fraction']} l2{p['lambda_l2']} n{nr_}{flag}",flush=True)
print(f"\nBEST on the selection half {best:.5f} (baseline {bs:.5f}, gain {best-bs:+.5f}, optimistic); "
      f"on the held-out half: gain {best_h-bh:+.5f}  <- the number to trust",flush=True)
print("params:",bestp,f"(saved with all trials to {OUT})",flush=True)
print(f"[{time.time()-t:.0f}s]",flush=True)
