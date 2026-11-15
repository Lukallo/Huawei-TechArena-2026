# Q1: how predictable is click/no-click from INPUT only? train r1 -> test r2 (and reverse). Writes pclick2.pkl (r2 rows, out-of-round p)
import pandas as pd, numpy as np, lightgbm as lgb
from scipy.stats import rankdata
def roc_auc_score(y,s):
    y=np.asarray(y); r=rankdata(s); n1=y.sum(); n0=len(y)-n1; return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
from feat_a import F, OUT
x1=pd.read_pickle(OUT+"rows1.pkl"); x2=pd.read_pickle(OUT+"rows2.pkl")
P=dict(objective='binary',learning_rate=0.03,num_leaves=31,min_data_in_leaf=100,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1,verbose=-1)
def fit(a,b,feats):
    m=lgb.train(P,lgb.Dataset(a[feats],a.evclk),500); return m,m.predict(b[feats])
print("univariate AUC on r2 (sign-free):")
for f in F:
    v=x2[f].fillna(-1); a=roc_auc_score(x2.evclk,v); print(f"  {f:14s} {max(a,1-a):.3f}")
for nm,feats in (("all",F),("no within-round timing",[f for f in F if f not in("pos","gap_prev","gap_next","mingap","rows_day","span","hour","day")]),("history only: rate",["rate","known"])):
    m,p2=fit(x1,x2,feats); _,p1=fit(x2,x1,feats)
    print(f"{nm:28s} r1->r2 AUC {roc_auc_score(x2.evclk,p2):.3f} | r2->r1 AUC {roc_auc_score(x1.evclk,p1):.3f} | mean p r2 {p2.mean():.3f} vs {x2.evclk.mean():.3f}")
    if nm=="all":
        imp=pd.Series(m.feature_importance("gain"),F).sort_values(ascending=False); print("  gain top:",", ".join(f"{k} {v/imp.sum():.2f}" for k,v in imp.head(8).items()))
        x2["p"]=p2
# deciles
x2["dec"]=pd.qcut(x2.p,10,labels=False)
t=x2.groupby("dec").agg(p=("p","mean"),click=("evclk","mean"),known=("known","mean"),nslate=("nslate","mean"),rows=("p","size"))
print(t.round(3).to_string())
x2[["rowid","user_id","timestamp","event_id","evclk","p","known","nvalid","pos","day","rate","u_ev"]].to_pickle(OUT+"pclick2.pkl")
