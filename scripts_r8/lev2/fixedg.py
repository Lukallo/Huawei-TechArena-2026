# 8 event-fold deltas at a FIXED weight (no fitting): python fixedg.py leg colfile g [rowsmap]
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import g2, numpy as np
from scipy.stats import rankdata, norm
def folds(b,y,ev,c,g,wt=None):
    pb=norm.ppf((rankdata(b)-.5)/len(b)); z=(c-c.mean())/c.std(); s=pb+g*z; ue=np.unique(ev); d=[]
    A=(lambda m,x: g2.fastauc(y[m],x[m])) if wt is None else (lambda m,x: g2.fastauc(y[m],x[m],wt[m]))
    for seed in (7,11):
        f=np.random.default_rng(seed).integers(0,4,len(ue))[np.searchsorted(ue,ev)]
        for k in range(4): m=f==k; d.append(A(m,s)-A(m,pb))
    d=np.array(d); return d.mean(), int((d>0).sum())
if __name__=="__main__":
    leg,cf,g=sys.argv[1],sys.argv[2],float(sys.argv[3]); L=g2.legs(); b,y,ev=L[leg]; c=np.load(cf).astype(float)
    if len(sys.argv)>4:
        d=np.load("data/r8/d6/box5_d6_rows.npy"); mr=np.load(sys.argv[4]); pos={v:i for i,v in enumerate(mr)}; c=c[np.array([pos[v] for v in d])]
    m,p=folds(b,y,ev,c,g); line=f"FIXED {os.path.basename(cf)} g={g} on {leg}: {m*1e5:+.2f}e-5 {p}/8"
    if leg=="va": m2,p2=folds(b,y,ev,c,g,np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),"actw_va.npy"))); line+=f" | vaW {m2*1e5:+.2f}e-5 {p2}/8"
    print(line); open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"gates.log"),"a").write(line+"\n")
