# box4 (moved from box/work/single/smoke/mk.py): SMOKE-ONLY single-cut seg / grp / ehc files for testing single_net.py; NOT the spec inputs.
# SMOKE-ONLY inputs (NOT the spec's per-frame files; box1 builds those): one cut (C4) for train and val rows of the K24 v_ cache.
import numpy as np, scipy.sparse as sp
from sklearn.decomposition import NMF; from sklearn.cluster import MiniBatchKMeans
T=np.load("data/train.npz"); C=1737331200+4*86400; NU,NI=54456,50000; rts=T["e_ts"][T["r_ev"]]; pre=rts<C
M=sp.csr_matrix((np.ones(pre.sum(),np.float32),(T["r_user"][pre],T["r_item"][pre])),shape=(NU,NI)); M.sum_duplicates()
grp=NMF(20,init="nndsvda",random_state=0,max_iter=100).fit(M).components_.argmax(0)
mix=np.zeros((NU,20)); np.add.at(mix,(T["r_user"][pre],grp[T["r_item"][pre]]),1.0); has=mix.sum(1)>0
seg=np.full(NU,20); seg[has]=MiniBatchKMeans(20,random_state=0,n_init=3).fit_predict(mix[has]/mix[has].sum(1,keepdims=True))
ev_pre=np.flatnonzero(T["e_ts"]<C); clk=np.bincount(T["r_ev"][pre],weights=T["r_click"][pre].astype(float),minlength=len(T["e_ts"]))>0
n=np.bincount(T["e_user"][ev_pre],minlength=NU); k=np.bincount(T["e_user"][ev_pre],weights=clk[ev_pre].astype(float),minlength=NU)
r=(k+1.06)/(n+1.06+0.61); ehc=np.log(r/(1-r)).astype(np.float32)
for nm,R in (("tr",np.load("box/work/k24/v_Rtr.npy")),("va",np.load("box/work/k24/v_Rva.npy"))):
    u=T["r_user"][R]; np.save(f"box/work/single/smoke/seg_{nm}.npy",seg[u].astype(np.int16)); np.save(f"box/work/single/smoke/grp_{nm}.npy",grp[T["r_item"][R]].astype(np.int16)); np.save(f"box/work/single/smoke/ehc_{nm}.npy",ehc[u])
print("smoke inputs ok")
