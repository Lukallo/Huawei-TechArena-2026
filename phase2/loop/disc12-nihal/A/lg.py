import numpy as np,pandas as pd
class _R:
    def __init__(s,t): s.t=t
    def summary(s):
        class Q: pass
        q=Q(); q.tables=[None,s.t]; return q
class Logit:
    def __init__(s,y,X): s.y=np.asarray(y,float); s.X=X
    def fit(s,disp=0):
        X=s.X.to_numpy(float); b=np.zeros(X.shape[1])
        for _ in range(30):
            p=1/(1+np.exp(-X@b)); H=(X*(p*(1-p))[:,None]).T@X; b=b+np.linalg.solve(H,X.T@(s.y-p))
        se=np.sqrt(np.diag(np.linalg.inv(H)))
        return _R(pd.DataFrame({'coef':b,'se':se,'z':b/se},index=s.X.columns).round(3))
def add_constant(X): X=X.copy(); X.insert(0,'const',1.0); return X
