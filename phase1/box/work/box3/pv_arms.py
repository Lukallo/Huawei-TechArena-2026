import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
T=np.load("data/train.npz"); Z=np.load("adx/pool_rg/pool_r6_rg.npz"); y=Z["y_va"].astype(int); ev=T["r_ev"][Z["va_rowidx"]]
fold=(ev.astype(np.int64)*np.int64(2654435761)%2**32)%4
MV=["dot","cos","dot_rk","dot_dmax","var","var_i","var_u","z","opt","z_rk","z_dmax","var_rk","var_dmax"]
D=pd.DataFrame(np.load("box/work/box3/postvar_cols.npy"),columns=MV)
base=np.load("box/work/box3/base_kept_va.npy"); zb=norm.ppf((pd.Series(base).rank().values-0.5)/len(base))
ZB=np.c_[zb,zb**2,base-pd.Series(base).groupby(ev).transform("max").values,np.log(pd.Series(base).groupby(ev).transform("sum").values)]
fa=lambda s: np.array([roc_auc_score(y[fold==f],s[fold==f]) for f in range(4)])
def cv(cols,R,lr=0.01,leaves=31,minleaf=400,extra=False):
    P=dict(objective="binary",learning_rate=lr,num_leaves=leaves,min_data_in_leaf=minleaf,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,num_threads=90,verbose=-1)
    oof=np.zeros(len(y))
    for f in range(4):
        tr,te=fold!=f,fold==f; m=LogisticRegression(C=100,max_iter=500).fit(ZB[tr],y[tr]); a,b=m.decision_function(ZB[tr]),m.decision_function(ZB[te])
        if not cols: oof[te]=b; continue
        X=D[cols].values; Xtr=np.c_[X[tr],zb[tr]] if extra else X[tr]; Xte=np.c_[X[te],zb[te]] if extra else X[te]
        bst=lgb.train(P,lgb.Dataset(Xtr,y[tr],init_score=a),R); oof[te]=b+bst.predict(Xte,raw_score=True)
    return oof
o0=cv([],0); a0=roc_auc_score(y,o0); f0=fa(o0)
V=["var","var_i","var_u","var_rk","var_dmax"]
for name,cols,kw in [("V lr.01 R250",V,{}),("V+zb lr.01 R250",V,dict(extra=True)),("V shallow 7lv R400",V,dict(leaves=7,minleaf=2000)),
                     ("V+zb shallow 7lv R400",V,dict(leaves=7,minleaf=2000,extra=True)),("MV shallow 7lv R400",MV,dict(leaves=7,minleaf=2000)),
                     ("M shallow 7lv R400",MV[:4],dict(leaves=7,minleaf=2000))]:
    R=400 if "R400" in name else 250; o=cv(cols,R,**kw)
    print(f"{name:24s} vs calib {roc_auc_score(y,o)-a0:+.5f} folds {np.round(fa(o)-f0,5)}",flush=True)
