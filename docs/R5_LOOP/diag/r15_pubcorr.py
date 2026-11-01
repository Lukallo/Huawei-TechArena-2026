import sys, numpy as np
from scipy.stats import spearmanr, rankdata
S=sys.argv[1]
E=np.load("data/eval.npz"); R=np.load("data/final_Rev.npy"); rid=E["r_rowid"][R]; ev=E["r_ev"][R]
ids=[];vals=[]
with open(f"{S}/atu_dl/40b.csv") as f:
    next(f)
    for line in f:
        a,b=line.rstrip().split(","); ids.append(a); vals.append(float(b))
pos={r:i for i,r in enumerate(ids)}; idx=np.array([pos[r] for r in rid.tolist()])
atu=np.array(vals)[idx]; print("rows",len(atu))
F={"atu":atu,"aa":np.load("data/aa/aa_ev.npy")[R],"kl24":np.load("data/r6_kl24_ev.npy"),"rglgb":np.load("data/rglgb_ev.npy"),"r6rg":np.load("data/r6_rg_ev.npy")}
def wr(a):
    o=np.lexsort((a,ev)); r=np.empty(len(a)); e=ev[o]; st=np.r_[0,np.flatnonzero(e[1:]!=e[:-1])+1]
    r[o]=np.arange(len(a))-np.repeat(st,np.diff(np.r_[st,len(a)])); return r
W={k:wr(v) for k,v in F.items()}
for k in ["kl24","rglgb","r6rg","aa"]:
    print(f"atu vs {k}: global {spearmanr(atu,F[k])[0]:.4f} within {np.corrcoef(W['atu'],W[k])[0,1]:.4f}")
rk=lambda s: rankdata(s)/len(s)-0.5
res=lambda a,b: a-b*(a@b)/(b@b)
b=rk(F["r6rg"])
for k in ["rglgb","aa"]: print("resid|r6rg corr atu vs",k, round(np.corrcoef(res(rk(atu),b),res(rk(F[k]),b))[0,1],4))
np.save(f"{S}/atu40b_ev_ourorder.npy",atu)
