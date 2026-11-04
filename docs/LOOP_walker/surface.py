"""Walker: full val quadratic surface of AUC around RAY/P5 for stacked directions; public-size bootstrap noise."""
import numpy as np, sys, time, itertools, json
from scipy.stats import norm, rankdata
from multiprocessing import Pool
D=sys.argv[1]; OUT=sys.argv[2]
Z=np.load(f"{D}/p5in_adx__pool_rg__pool_r6_rg.npz"); y=Z["y_va"].astype(np.int8); N=len(y); E=N//10
ld=lambda n: np.load(f"{D}/{n}").astype(np.float64).ravel()
pr=lambda x: norm.ppf((rankdata(x)-0.5)/len(x))
P5=ld("box2_PROBE_P5_va.npy"); z5=pr(P5)
z9=pr(ld("box2_PROBE_P9_va.npy")); z6=pr(ld("box2_PROBE_P6_va.npy")); z10=pr(ld("box2_PROBE_P10_va.npy"))
f24=ld("fm_f24_va.npy")
dirs={}
dirs["D9"]=z9-z5; dirs["D6"]=z6-z5; dirs["D10"]=z10-z5
g=dict(gA5=("box1c_gA5comp_dm_va.npy",0.0375),tb14=("rayin_gA__box2_gE_tb14max_va.npy",0.0175),limp=("box1c_gA_i_limp_x_i_ctr_W_va.npy",0.01625),
       anti10=("box1c_anti10_add_va.npy",0.01875),cdm=("jules_cdm_va.npy",-0.0125),L1=("box4_L1_va.npy",0.4))
for k,(f,w) in g.items(): dirs[k]=w*ld(f)
dirs["J6"]=0.025*ld("box1_j6n16_va.npy")
dirs["SWAP"]=0.07*(ld("magpie_f24jb015bu03_va.npy")-f24)
dirs["f24x"]=0.035*f24; dirs["w6bx"]=0.017*ld("wolf_w6b_va.npy"); dirs["r102x"]=0.01*ld("box3_r102_va.npy"); dirs["r95x"]=0.5*ld("p5in_probe_p4__r95off_va.npy")
names=list(dirs); K=len(names); Dm=np.column_stack([dirs[k] for k in names])
print("dirs",names); print("sd per unit:",{k:round(float(dirs[k].std()),5) for k in names})
pos=y==1; n1=pos.sum(); n0=N-n1
def auc(s):
    r=rankdata(s)  # average ties
    return (r[pos].sum()-n1*(n1+1)/2)/(n1*n0)
def auc_fast(s):
    o=np.argsort(s,kind="stable"); r=np.empty(N); r[o]=np.arange(1,N+1)
    return (r[pos].sum()-n1*(n1+1)/2)/(n1*n0)
base=z5; A0=auc_fast(base); print("AUC P5 %.6f"%A0, "RAY %.6f"%auc_fast(base+0.4*dirs["D9"]))
def f(w): return auc_fast(base+Dm@w)-A0
# design
rng=np.random.default_rng(1)
pts=[np.zeros(K)]
for k in range(K):
    for s in (-1,-0.5,0.5,1,1.5):
        w=np.zeros(K); w[k]=s; pts.append(w)
for a,b in itertools.combinations(range(K),2):
    for sa,sb in ((1,1),(1,-1),(-1,1),(0.6,0.6)):
        w=np.zeros(K); w[a]=sa; w[b]=sb; pts.append(w)
for _ in range(250):   # random sparse points, 3-5 active coords in [-1,1]
    w=np.zeros(K); idx=rng.choice(K,rng.integers(3,6),replace=False); w[idx]=rng.uniform(-1,1,len(idx)); pts.append(w)
pts=np.array(pts); print("design points",len(pts)); t=time.time()
with Pool(4) as p: fv=np.array(p.map(f,list(pts),chunksize=8))
print("evals done %.0fs"%(time.time()-t))
def feats(W):
    cols=[W[:,k] for k in range(K)]
    for a in range(K):
        for b in range(a,K): cols.append(W[:,a]*W[:,b])
    return np.column_stack(cols)
Xf=feats(pts); ntr=len(pts)-250
coef,*_=np.linalg.lstsq(Xf[:ntr],fv[:ntr],rcond=None)
pred=Xf@coef; print("fit rms (train) %.2fe-6, holdout rms %.2fe-6, holdout |f| mean %.1fe-6"%(np.sqrt(np.mean((pred[:ntr]-fv[:ntr])**2))*1e6,np.sqrt(np.mean((pred[ntr:]-fv[ntr:])**2))*1e6,np.abs(fv[ntr:]).mean()*1e6))
coef,*_=np.linalg.lstsq(Xf,fv,rcond=None)
grad=coef[:K]; H=np.zeros((K,K)); i=K
for a in range(K):
    for b in range(a,K):
        if a==b: H[a,a]=-2*coef[i]
        else: H[a,b]=H[b,a]=-coef[i]
        i+=1
# f(w) ~ grad.w - 0.5 w'Hw  ; c_k = 0.5 H_kk
print("\n%-7s %9s %9s %9s %9s %9s"%("dir","a_val e-6","c_val e-6","f(1) e-6","s*_val","f(s*) e-6"))
for k in range(K):
    a=grad[k]*1e6; c=0.5*H[k,k]*1e6; s=a/(2*c) if c>0 else np.nan
    print("%-7s %9.1f %9.1f %9.1f %9.2f %9.1f"%(names[k],a,c,a-c,s,a*a/(4*c) if c>0 else np.nan))
print("\nHessian/2 (c matrix, e-6):"); 
with np.printoptions(precision=0,suppress=True,linewidth=200): print(np.array2string(0.5*H*1e6,prefix=""))
print("corr of directions:"); C=np.corrcoef(Dm.T)
with np.printoptions(precision=2,suppress=True,linewidth=200): print(C)
# public-size bootstrap of the unit linear response: subsets of 15882 events
ev=np.arange(N).reshape(E,10); npub=15882; B=80
def unit_resp(seed):
    r=np.random.default_rng(seed); idx=ev[r.choice(E,npub,replace=False)].ravel()
    yy=y[idx]; p=yy==1; m1=p.sum(); m0=len(idx)-m1
    def au(s):
        o=np.argsort(s,kind="stable"); rr=np.empty(len(s)); rr[o]=np.arange(1,len(s)+1); return (rr[p].sum()-m1*(m1+1)/2)/(m1*m0)
    b=au(base[idx]); out=[]
    for k in range(K):
        out.append([au(base[idx]+s*Dm[idx,k])-b for s in (0.5,1.0)])
    out.append([au(base[idx]+0.4*Dm[idx,0])-b, au(base[idx]+0.4*Dm[idx,0]+Dm[idx,1])-b])
    return np.array(out)
t=time.time()
with Pool(4) as p: R=np.array(p.map(unit_resp,range(B)))
print("boot %.0fs"%(time.time()-t))
print("\npublic-size (15882 events) sd of f(1) per direction, e-6, and sd of f(0.5):")
for k in range(K): print("%-7s sd f(1) %6.1f  sd f(.5) %6.1f   mean f(1) %7.1f"%(names[k],R[:,k,1].std()*1e6,R[:,k,0].std()*1e6,R[:,k,1].mean()*1e6))
print("RAY (0.4 D9): sd %.1f mean %.1f ; RAY+D6: sd %.1f"%(R[:,K,0].std()*1e6,R[:,K,0].mean()*1e6,R[:,K,1].std()*1e6))
np.savez(OUT,names=np.array(names),grad=grad,H=H,pts=pts,fv=fv,boot=R,coef=coef)
