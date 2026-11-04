import sys,csv; sys.path.insert(0,"work"); from common import *
from scipy.stats import spearmanr
def readcsv(p):
    ids=[];v=[]
    with open(p) as fh:
        r=csv.reader(fh); next(r)
        for a,b in r: ids.append(a); v.append(float(b))
    return np.array(ids),np.array(v)
i5,p5c=readcsv("dl/box2_PROBE_P5.csv"); i9,p9=readcsv("dl/box2_PROBE_P9.csv"); i6,p6=readcsv("dl/box2_PROBE_P6.csv"); i10,p10=readcsv("dl/box2_PROBE_P10.csv"); assert (i5==i9).all() and (i5==i6).all() and (i5==i10).all()
p5v=np.load("dl/box2_PROBE_P5_va.npy").astype(float); rk=lambda x: rankdata(x)/len(x)
def z(stem):
    va=np.load(f"dl/{stem}_va.npy").astype(float).ravel(); e=np.load(f"dl/{stem}_ev.npy").astype(float).ravel(); m,s=va.mean(),va.std(); zv=(va-m)/s; lo,hi=np.percentile(zv,[0.1,99.9]); return np.clip((e-m)/s,lo,hi), np.clip(zv,lo,hi)
P9={"box1c_gA5comp_dm":0.0375,"box2_gE_tb14max":0.0175,"box1c_gA_i_limp_x_i_ctr_W":0.01625,"box1c_anti10_add":0.01875,"jules_cdm":-0.0125}
offe=0.4*np.load("dl/box4_L1_ev.npy").astype(float).ravel(); offv=0.4*np.load("dl/box4_L1_va.npy").astype(float).ravel()
for k,g in P9.items(): e,v=z(k); offe=offe+g*e; offv=offv+g*v
dr=rk(p9)-rk(p5c); drv=rk(p5v+offv)-rk(p5v)
print(f"P9 vs P5: Spearman {spearmanr(p9,p5c)[0]:.6f}; sd rank change ev {dr.std():.5f} (val analog {drv.std():.5f}); corr(rank change, off_ev) {np.corrcoef(dr,offe)[0,1]:.3f} (val analog {np.corrcoef(drv,offv)[0,1]:.3f})")
# P6 = P5 + 0.024*s2pt ; P10 = P5 + 0.025*J6
for nm,pc,stem,g in [("P6",p6,"box4_s2pt",0.024),("P10",p10,"box1_j6n16",0.025)]:
    try:
        e,v=z(stem); dr=rk(pc)-rk(p5c); drv=rk(p5v+g*v)-rk(p5v); print(f"{nm} vs P5: Spearman {spearmanr(pc,p5c)[0]:.6f}; sd rank change {dr.std():.5f} (val {drv.std():.5f}); corr(rank change, off_ev) {np.corrcoef(dr,e)[0,1]:.3f} (val analog {np.corrcoef(drv,v)[0,1]:.3f})")
    except Exception as ex: print(nm,"skip",ex)
