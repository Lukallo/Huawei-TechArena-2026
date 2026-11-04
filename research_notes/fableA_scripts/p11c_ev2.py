import sys; sys.path.insert(0,"work"); from common import *
from scipy.stats import norm, spearmanr
import csv
def readcsv(p):
    ids=[];v=[]
    with open(p) as fh:
        r=csv.reader(fh); next(r)
        for a,b in r: ids.append(a); v.append(float(b))
    return np.array(ids),np.array(v)
i5,p5c=readcsv("dl/box2_PROBE_P5.csv"); i11,p11=readcsv("dl/box2_PROBE_P11c_L11_c125.csv"); assert (i5==i11).all()
Z=np.load("dl/box_pool.npz"); evr=Z["ev_rowid"].astype(str); print("pool ev_rowid == csv order:", (evr==i5).all(), "| eval.npz r_rowid == csv order:", (np.load("dl/eval.npz")["r_rowid"].astype(str)==i5).all() if False else "n/a")
p5v=np.load("dl/box2_PROBE_P5_va.npy").astype(float)
comps={"L1":("box4_L1",0.44,True),"cdm":("jules_cdm",-0.015625,False),"anti10":("box1c_anti10_add",0.015,False),"limpctr":("box1c_gA_i_limp_x_i_ctr_W",0.0073125,False)}
M=len(p5c); offe=np.zeros(M); pieces={}
for k,(stem,g,raw) in comps.items():
    va=np.load(f"dl/{stem}_va.npy").astype(float).ravel(); e=np.load(f"dl/{stem}_ev.npy").astype(float).ravel(); assert len(e)==M
    if not raw:
        m,s=va.mean(),va.std(); zv=(va-m)/s; lo,hi=np.percentile(zv,[0.1,99.9]); e=np.clip((e-m)/s,lo,hi)
    pieces[k]=g*e; offe+=g*e
rk=lambda x: rankdata(x)/len(x)
dr=rk(p11)-rk(p5c)
print("corr(rank change, off_ev) %.3f; per piece: "%np.corrcoef(dr,offe)[0,1] + ", ".join(f"{k} {np.corrcoef(dr,v)[0,1]:+.3f} (sd {v.std():.4f})" for k,v in pieces.items()))
# jules-style: P5 ev score via quantile map of P5 CSV ranks onto P5 val score quantiles
q=rk(p5c); p5e=np.quantile(p5v,np.clip(q,0,1)); cand=p5e+offe
print(f"semantic rebuild: Spearman(cand, P11c) {spearmanr(cand,p11)[0]:.7f}; corr of rank increments {np.corrcoef(rk(cand)-rk(p5c),dr)[0,1]:.4f}")
# diagnostic: is the P5 CSV a monotone transform of a probit-ish score? check logit(p5c) vs quantile-mapped score
lg=np.log(p5c/(1-p5c)); print(f"corr(logit P5csv, quantile-mapped val score) {np.corrcoef(lg,p5e)[0,1]:.4f}; sd logit {lg.std():.3f} sd val score {p5v.std():.3f}")
