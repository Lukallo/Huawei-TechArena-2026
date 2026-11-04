import sys; sys.path.insert(0,"work"); from common import *
from scipy.stats import norm, spearmanr
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; N=len(rows)
p5=np.load("dl/box2_PROBE_P5_va.npy").astype(float)
comps={"L1":("box4_L1",0.44,True),"cdm":("jules_cdm",-0.015625,False),"anti10":("box1c_anti10_add",0.015,False),"limpctr":("box1c_gA_i_limp_x_i_ctr_W",0.0073125,False)}
off=np.zeros(N)
for k,(stem,g,raw) in comps.items():
    va=np.load(f"dl/{stem}_va.npy").astype(float).ravel()
    if not raw:
        zv=(va-va.mean())/va.std(); lo,hi=np.percentile(zv,[0.1,99.9]); va=np.clip(zv,lo,hi)
    off+=g*va
rk=lambda x: rankdata(x)/len(x)
dr=rk(p5+off)-rk(p5)
print(f"val analog: sd(rank change) {dr.std():.5f}; Spearman(P5+off,P5) {spearmanr(p5+off,p5)[0]:.6f}; corr(rank change, off) all rows {np.corrcoef(dr,off)[0,1]:.3f}")
d10=dr.reshape(-1,10); o10=off.reshape(-1,10); dw=(d10-d10.mean(1,keepdims=True)).ravel(); ow=(o10-o10.mean(1,keepdims=True)).ravel()
print(f"   within-event corr {np.corrcoef(dw,ow)[0,1]:.3f}; sd(off) {off.std():.4f}; within sd(off) {ow.std():.4f}")
# the eval statistic was 0.147 all / 0.148 within with sd(rank change) 0.00629
