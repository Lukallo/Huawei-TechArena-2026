"""Overfitting / train-vs-eval diagnostic on the eval-like split."""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
cols=open("data/v4ucu_cols.txt").read().split("\n"); j=cols.index("postU_pclick")
Xtr,ytr,Xva,yva=(np.load(f"data/v4ucu_{k}.npy") for k in ("Xtr","ytr","Xva","yva"))
lgt=lambda p:np.log(np.clip(p,1e-7,1-1e-7)/(1-np.clip(p,1e-7,1-1e-7)))
itr,iva=lgt(Xtr[:,j]),lgt(Xva[:,j])
P=dict(objective="binary",learning_rate=0.02,num_leaves=15,min_data_in_leaf=3000,feature_fraction=0.5,bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=12,seed=1,feature_pre_filter=False)
m=lgb.train(P,lgb.Dataset(Xtr,ytr,init_score=itr),1500)
ptr=1/(1+np.exp(-(m.predict(Xtr,raw_score=True)+itr))); pva=1/(1+np.exp(-(m.predict(Xva,raw_score=True)+iva)))
# subsample train AUC (full is slow)
s=np.random.default_rng(0).choice(len(ytr),400000,replace=False)
print(f"train AUC {roc_auc_score(ytr[s],ptr[s]):.4f}  |  eval-like val AUC {roc_auc_score(yva,pva):.4f}  |  gap {roc_auc_score(ytr[s],ptr[s])-roc_auc_score(yva,pva):+.4f}")
# drop 'memorising' per-user/item raw count features, keep smoothed/Bayesian
drop=[c for c in cols if c in ("u_imp","u_clk","i_imp","i_clk","ui_imp","ui_clk","u_lc_all","i_lc_all","ui_lc","i_nusers")]
keep=[i for i,c in enumerate(cols) if c not in drop]
ne=len(yva)//10;Y=yva.reshape(ne,10);rng=np.random.default_rng(1)
def paired(a,b):
    d=[roc_auc_score(Y[i].ravel(),b.reshape(ne,10)[i].ravel())-roc_auc_score(Y[i].ravel(),a.reshape(ne,10)[i].ravel()) for i in (rng.integers(0,ne,ne) for _ in range(200))]
    return f"{np.mean(d):+.5f} ({np.percentile(d,2.5):+.5f}..{np.percentile(d,97.5):+.5f})"
m2=lgb.train(P,lgb.Dataset(Xtr[:,keep],ytr,init_score=itr),1500)
pv2=1/(1+np.exp(-(m2.predict(Xva[:,keep],raw_score=True)+iva)))
print(f"drop {len(drop)} raw-count features: val {roc_auc_score(yva,pv2):.5f}  vs full {roc_auc_score(yva,pva):.5f}  paired {paired(pva,pv2)}")
# stronger reg
for lam in (50,200):
    for mdl_leaves in (15,7):
        Ps=dict(P,lambda_l2=lam,num_leaves=mdl_leaves,min_data_in_leaf=5000)
        mm=lgb.train(Ps,lgb.Dataset(Xtr,ytr,init_score=itr),2000)
        pp=1/(1+np.exp(-(mm.predict(Xva,raw_score=True)+iva)))
        print(f"  lambda_l2={lam} leaves={mdl_leaves}: val {roc_auc_score(yva,pp):.5f}  paired vs base {paired(pva,pp)}")
