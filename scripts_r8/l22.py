# L22 seg20: user segment x item group lift. Same construction as bg/l1b.py; mode val|eval.
# eval: labels strictly before 2025-01-27 00:00 UTC; impressions pre-cutoff + target users' own slates; output in pool ev_rowid order.
import sys, numpy as np, scipy.sparse as sp
from sklearn.decomposition import NMF
from sklearn.cluster import MiniBatchKMeans
R=r"C:\Users\Adarsh Arun\Downloads\Huawei-TechArena-2026\data"
S=r"C:\Users\ADARSH~1\AppData\Local\Temp\claude\C--Users-Adarsh-Arun-Downloads-Huawei-TechArena-2026\a6c77f79-2658-4c67-a075-9306edae804d\scratchpad"
NU, NI, G, K, KS = 54456, 50000, 20, 300, 20
mode=sys.argv[1]
T=np.load(R+r"\train.npz")
ets, ev, it, us, yy = T["e_ts"], T["r_ev"], T["r_item"], T["r_user"], T["r_click"].astype(float)
rts=ets[ev]
P=np.load(S+r"\pool\pool_r6_rg.npz", allow_pickle=True)
if mode=="val":
    CUT=1737676800; ridx=P["va_rowidx"]; tu, ti = us[ridx], it[ridx]
else:
    CUT=1737936000; E=np.load(R+r"\eval.npz", allow_pickle=True)
    ix={r:i for i,r in enumerate(E["r_rowid"].astype(str))}
    perm=np.array([ix[r] for r in P["ev_rowid"].astype(str)])
    assert len(np.unique(perm))==len(perm)==len(E["r_rowid"])
    tu, ti = E["r_user"][perm], E["r_item"][perm]
pre=rts<CUT
print(mode, "pre rows", pre.sum(), "max pre ts", rts[pre].max(), "target rows", len(tu), flush=True)
M=sp.csr_matrix((np.ones(pre.sum()+len(ti),np.float32),(np.r_[us[pre],tu],np.r_[it[pre],ti])),shape=(NU,NI))
H=NMF(G,init="nndsvda",beta_loss="kullback-leibler",solver="mu",max_iter=150,random_state=0).fit(M).components_
g=(H/H.sum(1,keepdims=True)).argmax(0)
gi=g[it[pre]]
uidx=np.r_[us[pre],tu]; gg=np.r_[g[it[pre]],g[ti]]
U=sp.csr_matrix((np.ones(len(uidx),np.float32),(uidx,gg)),shape=(NU,G)).toarray()
U=U/np.maximum(U.sum(1,keepdims=True),1)
seg=MiniBatchKMeans(KS,random_state=0,n_init=3).fit_predict(U)
s_pre=seg[us[pre]]; key2=s_pre*G+gi
c2=np.bincount(key2,weights=yy[pre],minlength=KS*G); n2=np.bincount(key2,minlength=KS*G)
cs=np.bincount(s_pre,weights=yy[pre],minlength=KS)/np.bincount(s_pre,minlength=KS)
cg=np.bincount(gi,weights=yy[pre],minlength=G)/np.bincount(gi,minlength=G); cb=yy[pre].mean()
e=(cs[:,None]*cg[None,:]/cb).ravel()
lf=np.log((c2+K*e)/(n2+K))-np.log(e)
col=lf[seg[tu]*G+g[ti]].astype(np.float32)
out=S+(r"\r8\L22_seg20_va_rebuild.npy" if mode=="val" else r"\r8\L22_seg20_ev_poolorder.npy")
np.save(out,col)
f=np.isfinite(col); print("saved",out,"finite",f.mean(),"mean",col[f].mean(),"sd",col[f].std(), "segs empty pre", (np.bincount(s_pre,minlength=KS)==0).sum())
if mode=="val":
    old=np.load(S+r"\cand\fable_L22_seg20_va.npy"); m=np.isfinite(old)&f
    print("repro corr", np.corrcoef(col[m],old[m])[0,1], "nan match", (np.isfinite(old)==f).all())
