import numpy as np, pandas as pd
def logit(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))
def fit(x,y,g,offset=None):
    """logistic y ~ a + b*x (or intercept-only with offset), Newton; cluster-robust (by g) SE"""
    X=np.column_stack([np.ones_like(x),x]) if offset is None else np.ones((len(y),1))
    off=np.zeros(len(y)) if offset is None else offset
    b=np.zeros(X.shape[1])
    for _ in range(50):
        p=1/(1+np.exp(-(X@b+off))); W=p*(1-p); H=X.T@(X*W[:,None]); b=b+np.linalg.solve(H,X.T@(y-p))
    p=1/(1+np.exp(-(X@b+off))); W=p*(1-p); Hi=np.linalg.inv(X.T@(X*W[:,None]))
    S=pd.DataFrame(X*(y-p)[:,None]).groupby(np.asarray(g)).sum().values; V=Hi@(S.T@S)@Hi
    return b,np.sqrt(np.diag(V))
def report(name,q,y,g):
    q=np.asarray(q,float); y=np.asarray(y,float)
    (a,b),(sa,sb)=fit(logit(q),y,g); (a0,),(sa0,)=fit(None if False else logit(q),y,g,offset=logit(q))
    d=pd.DataFrame({"y":y-q,"g":g}).groupby("g").y.sum(); se_m=np.sqrt(len(d))*d.std()/len(y)
    s=f"{name:44s} n {len(y):5d} users {pd.Series(g).nunique():5d} | mean q {q.mean():.3f} mean y {y.mean():.3f} (y-q {y.mean()-q.mean():+.3f} SE {se_m:.3f}) | slope {b:.2f} (SE {sb:.2f}, z(b-1) {(b-1)/sb:+.1f}) intercept {a:+.2f} ({sa:.2f}) | CITL (slope fixed 1) {a0:+.2f} ({sa0:.2f})"
    print(s,flush=True); return dict(name=name,n=len(y),mq=q.mean(),my=y.mean(),se_m=se_m,slope=b,se_b=sb,icpt=a,se_a=sa,citl=a0,se_citl=sa0)
