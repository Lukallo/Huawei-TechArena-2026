"""Build B+L22+LSE probe CSVs. All on the CSV probit-rank scale: s = probit((rank-0.5)/n) of the B+L22 CSV; z_e = standardised log sum_j exp(s_j) per event
(VAL constants from box5_BL22_va 80d4e368, the same scale); out = rank/(n+1) of s + g*z_e, '%.7f', LF. Events = contiguous blocks of 10 in CSV (pool) order (asserted)."""
import csv, hashlib, sys; sys.path.insert(0,"work"); from common import *
from scipy.special import logsumexp
from scipy.stats import norm, spearmanr
md5=lambda p: hashlib.md5(open(p,"rb").read()).hexdigest()
assert md5("dl/box2_B_L22.csv").startswith("f6d59085")
ids=[];v=[]
with open("dl/box2_B_L22.csv") as fh:
    r=csv.reader(fh); next(r)
    for a,b in r: ids.append(a); v.append(float(b))
ids=np.array(ids); p0=np.array(v); n=len(p0); assert n==529390
Z=np.load("dl/box_pool.npz"); assert (Z["ev_rowid"].astype(str)==ids).all()
E=np.load("dl/data/data/eval.npz"); pos={r:i for i,r in enumerate(E["r_rowid"].astype(str))}; perm=np.array([pos[r] for r in ids]); evc=E["r_ev"][perm]
assert (evc.reshape(-1,10)==evc.reshape(-1,10)[:,:1]).all() and len(np.unique(evc.reshape(-1,10)[:,0]))==n//10
va=np.load("dl/box5_BL22_va.npy").astype(float); lv=logsumexp(va.reshape(-1,10),axis=1); m,sd=lv.mean(),lv.std()
s=norm.ppf((rankdata(p0)-0.5)/n); le=logsumexp(s.reshape(-1,10),axis=1); z=np.repeat((le-m)/sd,10)
print(f"ev: sd(s) {s.std():.4f} (val base {va.std():.4f}); z_ev mean {z.mean():+.4f} sd {z.std():.4f}")
np.save("dl/tyler_BL22_lse_ev_poolorder.npy",z.astype(np.float32)); print("ev column md5", md5("dl/tyler_BL22_lse_ev_poolorder.npy")[:8])
for g in [-0.005,-0.010]:
    c=s+g*z; rr=rankdata(c,method="ordinal"); p=rr/(n+1.0); txt=np.char.mod('%.7f',p); assert len(set(txt.tolist()))==n
    out=f"dl/box2_BL22_LSE{int(round(-g*1000)):03d}.csv"
    with open(out,"w",newline="") as fh:
        w=csv.writer(fh,lineterminator="\n"); w.writerow(["rowid","predicted_probability"])
        for a,b in zip(ids,txt): w.writerow([a,b])
    q=np.array([float(t) for t in txt])
    print(f"{out}: md5 {md5(out)} | rows {n} unique {len(set(txt.tolist()))==n} range ({q.min():.7f},{q.max():.7f}) | Spearman vs B+L22 {spearmanr(q,p0)[0]:.6f} | within-event order unchanged: {np.all(np.argsort(c.reshape(-1,10),1)==np.argsort(s.reshape(-1,10),1))}")
