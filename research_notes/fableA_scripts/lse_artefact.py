"""Is the d6 LSE gain a base-composition artefact? Build the VAL base the d6 way (18 C6-available members at P5 counts + P5's non-blend part)
and the d6 base the full way is impossible; so compare LSE gain on: val full P5, val 18-member P5, and d6 18-member (box3 d6 base family)."""
import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.special import logsumexp
from scipy.stats import norm
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); evs=r_ev[rows].reshape(-1,10)[:,0]
X=np.load("dl/box3_r170_X_c4.npy").astype(float); X6=np.load("dl/box3_r171_X_d6.npy").astype(float); avail=~np.isnan(X6).any(0)
wv=np.array(json.load(open("dl/r170_final_weights.json"))["w_p5_control_all_c4"]); NB=np.load("dl/box3_P5_nonblend_va.npy").astype(float).ravel()
p5=np.load("dl/box2_PROBE_P5_va.npy").astype(float)
pr=lambda c: norm.ppf(rankdata(c)/(len(c)+1)); rn=lambda c: rankdata(c)/len(c)
XP=np.column_stack([rn(X[:,k]) for k in range(X.shape[1])])
full=pr(XP@(wv/wv.sum()))+NB; part=pr(XP[:,avail]@(wv[avail]/wv[avail].sum()))+NB
print(f"val: full-P5 rebuild AUC {AUC(y,full):.6f} (P5 {AUC(y,p5):.6f}); 18-member P5 {AUC(y,part):.6f}; held weight share {1-wv[avail].sum()/wv.sum():.3f}")
lse=lambda x: logsumexp(x.reshape(-1,10),axis=1)
def gain(base,yy,g,mask=None):
    z=lse(base); z=(z-z.mean())/z.std(); c=base+g*np.repeat(z,10); m=np.ones(len(yy),bool) if mask is None else mask
    return (AUC(yy[m],c[m])-AUC(yy[m],base[m]))*1e6
f=fold(r_ev[rows])
for nm,b in [("val full P5",full),("val 18-member P5",part),("val P5 shipped",p5)]:
    print(f"{nm:20s}: LSE g -0.005 {gain(b,y,-0.005):+6.1f} | g -0.01 {gain(b,y,-0.01):+6.1f} halves {np.round([gain(b,y,-0.01,f==k) for k in range(4)],0)} | g -0.02 {gain(b,y,-0.02):+6.1f}")
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fr=np.repeat(~np.isin(ev6,evs),10)
part6=pr((X6[:,avail]*wv[avail]).sum(1)/wv[avail].sum())
print(f"d6 18-member blend only (no offsets): LSE g -0.01 {gain(part6,y6,-0.01,fr):+6.1f}, g -0.02 {gain(part6,y6,-0.02,fr):+6.1f}")
part_noNB=pr(XP[:,avail]@(wv[avail]/wv[avail].sum()))
print(f"val 18-member blend only (no offsets): LSE g -0.01 {gain(part_noNB,y,-0.01):+6.1f}, g -0.02 {gain(part_noNB,y,-0.02):+6.1f}")
