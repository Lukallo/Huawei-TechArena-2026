import numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
D="data"; L="data/luka_v94/data"
mR=np.load(f"{D}/ovn_Rva.npy"); sR=np.load(f"{L}/s4_Rva.npy"); keep=np.isin(mR,sR)
y=np.load(f"{D}/ovn_yva.npy")[keep]
rg=np.load(f"{D}/pt2rglgb_pva_bag.npy")[keep]; kl=np.load(f"{D}/r6_kl24_va.npy")
cols=open(f"{D}/ovn_cols.txt").read().split(); X=np.load(f"{D}/ovn_Xva.npy",mmap_mode="r")
g=lambda c: np.asarray(X[:,cols.index(c)])[keep]
seg={ "h_len":np.digitize(g("h_len"),[0.5,4.5,19.5]), "u_imp":np.digitize(g("u_imp"),[0.5,10,30,100,200]),
      "delay":np.digitize(g("hrs_since_cut"),[12,24,48]), "span":np.digitize(g("h_span_h"),[24,96,240]),
      "kappa":np.digitize(g("sph_kappa"),np.nanquantile(g("sph_kappa"),[.2,.4,.6,.8]))}
rk=lambda s: rankdata(s)/len(s); Rk,Rr=rk(kl),rk(rg)
pr=lambda s: norm.ppf(rankdata(s)/(len(s)+1)); Zk,Zr=pr(kl),pr(rg)
nE=len(y)//10; rng=np.random.default_rng(0); W=np.arange(0,0.71,0.05)
out={}
for rep in range(2):
    half=np.repeat(rng.random(nE)<0.5,10)
    for tr in (half,~half):
        te=~tr
        wg=max(W,key=lambda w:A(y[tr],(1-w)*Rk[tr]+w*Rr[tr])); base=A(y[te],(1-wg)*Rk[te]+wg*Rr[te])
        out.setdefault("global_w",[]).append(base)
        for nm,s in seg.items():
            ws=np.full(len(y),wg)
            for v in np.unique(s):
                m=tr&(s==v)
                # fit per-seg weight holding other segments at wg (coordinate step)
                def f(w):
                    q=ws.copy(); q[m]=w; return A(y[tr],(1-q[tr])*Rk[tr]+q[tr]*Rr[tr])
                ws[s==v]=max(W,key=f)
            out.setdefault(nm,[]).append(A(y[te],(1-ws[te])*Rk[te]+ws[te]*Rr[te])-base)
        # logistic stacker with segment interactions on probit ranks
        F=[Zk,Zr]+[ (s==v)*Zr for s in seg.values() for v in np.unique(s)[1:]]+[(s==v)*1.0 for s in seg.values() for v in np.unique(s)[1:]]
        F=np.column_stack(F); lr=LogisticRegression(C=1.0,max_iter=500).fit(F[tr],y[tr])
        out.setdefault("logit_stack",[]).append(A(y[te],lr.decision_function(F[te]))-base)
        F0=np.column_stack([Zk,Zr]); lr0=LogisticRegression(max_iter=500).fit(F0[tr],y[tr])
        out.setdefault("logit_2col",[]).append(A(y[te],lr0.decision_function(F0[te]))-base)
        print("fold done", wg, flush=True)
for k,v in out.items():
    v=np.array(v); print(f"{k:12s} {v.mean():+.5f} folds {np.round(v,5)}")
