import numpy as np
from scipy.stats import rankdata, spearmanr, norm
from sklearn.metrics import roc_auc_score as A
D="data"; L="data/luka_v94/data"
mR=np.load(f"{D}/ovn_Rva.npy"); sR=np.load(f"{L}/s4_Rva.npy"); keep=np.isin(mR,sR)
y=np.load(f"{D}/ovn_yva.npy")[keep]
assert (np.load(f"{D}/pt2rglgb_Rva.npy")==mR).all()
rg=np.load(f"{D}/pt2rglgb_pva_bag.npy")[keep]; kl=np.load(f"{D}/r6_kl24_va.npy"); rgb=np.load(f"{D}/r6_rg_va.npy")
pr=lambda s: norm.ppf(rankdata(s)/(len(s)+1))
zk,zr=pr(kl),pr(rg)
print("AUC kl24",A(y,kl),"rglgb",A(y,rg),"r6rg(in-sample)",A(y,rgb))
print("spearman val rglgb-kl24",spearmanr(rg,kl)[0])
# within-class correlations
for c in (0,1): print("class",c,"r",np.corrcoef(zk[y==c],zr[y==c])[0,1])
best=max(((w,A(y,(1-w)*rankdata(kl)+w*rankdata(rg))) for w in np.arange(0,0.61,0.05)),key=lambda t:t[1]); print("best rank w",best, "gain",best[1]-A(y,kl))
def binorm(a1,a2,r):
    d1,d2=np.sqrt(2)*norm.ppf(a1),np.sqrt(2)*norm.ppf(a2)
    d2b=(d1**2+d2**2-2*r*d1*d2)/(1-r**2)
    return norm.cdf(np.sqrt(d2b)/np.sqrt(2))
r=np.mean([np.corrcoef(zk[y==c],zr[y==c])[0,1] for c in (0,1)])
pred=binorm(A(y,kl),A(y,rg),r); print("binormal pred",pred,"gain",pred-A(y,kl), "ratio actual/pred",(best[1]-A(y,kl))/(pred-A(y,kl)))
np.save(f"{'C:/Users/ADARSH~1/AppData/Local/Temp/claude/C--Users-Adarsh-Arun-Downloads-Huawei-TechArena-2026/a6c77f79-2658-4c67-a075-9306edae804d/scratchpad'}/r_cal.npy",np.array([r]))
# hypothetical third partner vs r6_rg val blend (in-sample AUC 0.8175)
base=A(y,rgb)
for a3 in (0.8060,0.8090,0.8100,0.8115):
  for rr in (0.93,0.94,0.95,0.96):
    print(f"partner {a3} r {rr}: gain {binorm(base,a3,rr)-base:+.5f}")
