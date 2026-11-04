"""Walker v2: pieces in their in-P9 units (OLS of D9 on pieces, event-mean + within split), residual R9; quadratic surface; public-size bootstrap."""
import numpy as np, sys, time, itertools
from scipy.stats import norm, rankdata
from multiprocessing import Pool
D=sys.argv[1]; OUT=sys.argv[2]
Z=np.load(f"{D}/p5in_adx__pool_rg__pool_r6_rg.npz"); y=Z["y_va"].astype(np.int8); N=len(y); E=N//10
ld=lambda n: np.load(f"{D}/{n}").astype(np.float64).ravel()
pr=lambda x: norm.ppf((rankdata(x)-0.5)/len(x))
z5=pr(ld("box2_PROBE_P5_va.npy")); z9=pr(ld("box2_PROBE_P9_va.npy")); z6=pr(ld("box2_PROBE_P6_va.npy")); z10=pr(ld("box2_PROBE_P10_va.npy"))
f24=ld("fm_f24_va.npy"); D9=z9-z5
raw=dict(gA5="box1c_gA5comp_dm_va.npy",tb14="rayin_gA__box2_gE_tb14max_va.npy",limp="box1c_gA_i_limp_x_i_ctr_W_va.npy",anti10="box1c_anti10_add_va.npy",cdm="jules_cdm_va.npy",L1="box4_L1_va.npy")
em=lambda v: np.repeat(v.reshape(-1,10).mean(1),10); wi=lambda v: v-em(v)
cols=[]; 
for k,f in raw.items():
    v=ld(f); cols+= [em(v),wi(v)]
Xp=np.column_stack(cols); beta,*_=np.linalg.lstsq(Xp,D9,rcond=None); fit=Xp@beta
print("OLS D9 ~ pieces(em,wi): R2 %.4f"%(1-((D9-fit)**2).sum()/((D9-D9.mean())**2).sum()))
dirs={}
for i,k in enumerate(raw):
    dirs[k]=Xp[:,2*i]*beta[2*i]+Xp[:,2*i+1]*beta[2*i+1]
    print("%-7s coef em %+.5f wi %+.5f  unit sd %.5f  share of D9 var %.3f"%(k,beta[2*i],beta[2*i+1],dirs[k].std(),np.dot(dirs[k],D9)/np.dot(D9,D9)))
dirs["R9"]=D9-fit; print("R9 sd %.5f share %.3f"%(dirs["R9"].std(),np.dot(dirs["R9"],D9)/np.dot(D9,D9)))
dirs["D6"]=z6-z5; dirs["D10"]=z10-z5; dirs["J6"]=0.025*ld("box1_j6n16_va.npy"); dirs["SWAP"]=0.07*(ld("magpie_f24jb015bu03_va.npy")-f24)
dirs["f24x"]=0.035*f24; dirs["w6bx"]=0.017*ld("wolf_w6b_va.npy"); dirs["r102x"]=0.01*ld("box3_r102_va.npy"); dirs["r95x"]=0.5*ld("p5in_probe_p4__r95off_va.npy")
names=list(dirs); K=len(names); Dm=np.column_stack([dirs[k] for k in names]); P9IDX=list(range(7))
pos=y==1; n1=pos.sum(); n0=N-n1
def auc_fast(s):
    o=np.argsort(s,kind="stable"); r=np.empty(N); r[o]=np.arange(1,N+1); return (r[pos].sum()-n1*(n1+1)/2)/(n1*n0)
base=z5; A0=auc_fast(base)
wray=np.zeros(K); wray[P9IDX]=0.4
print("AUC P5 %.6f  P9 recon %.6f (true %.6f)  RAY %.6f"%(A0,auc_fast(base+Dm[:,P9IDX].sum(1)),auc_fast(z9),auc_fast(base+Dm@wray)))
def f(w): return auc_fast(base+Dm@w)-A0
rng=np.random.default_rng(2); pts=[np.zeros(K)]
for k in range(K):
    for s in (-1,-0.5,0.5,1,1.5):
        w=np.zeros(K); w[k]=s; pts.append(w)
for a,b in itertools.combinations(range(K),2):
    for sa,sb in ((1,1),(1,-1),(-1,1),(0.6,0.6)):
        w=np.zeros(K); w[a]=sa; w[b]=sb; pts.append(w)
for _ in range(300):
    w=np.zeros(K); idx=rng.choice(K,rng.integers(3,8),replace=False); w[idx]=rng.uniform(-1,1.2,len(idx)); pts.append(w)
for _ in range(100):   # around RAY: all P9 pieces near 0.4 plus perturbations
    w=wray.copy(); w[P9IDX]+=rng.uniform(-0.4,0.6,7); idx=rng.choice(range(7,K),2,replace=False); w[idx]=rng.uniform(-0.5,1,2); pts.append(w)
pts=np.array(pts); print("design",len(pts)); t=time.time()
with Pool(4) as p: fv=np.array(p.map(f,list(pts),chunksize=8))
print("evals %.0fs"%(time.time()-t))
def feats(W):
    c=[W[:,k] for k in range(K)]
    for a in range(K):
        for b in range(a,K): c.append(W[:,a]*W[:,b])
    return np.column_stack(c)
Xf=feats(pts); ntr=len(pts)-400
coef,*_=np.linalg.lstsq(Xf[:ntr],fv[:ntr],rcond=None); pred=Xf@coef
print("fit rms train %.2f, holdout(random) %.2f, holdout(near RAY) %.2f e-6"%(np.sqrt(np.mean((pred[:ntr]-fv[:ntr])**2))*1e6,np.sqrt(np.mean((pred[ntr:ntr+300]-fv[ntr:ntr+300])**2))*1e6,np.sqrt(np.mean((pred[ntr+300:]-fv[ntr+300:])**2))*1e6))
coef,*_=np.linalg.lstsq(Xf,fv,rcond=None); grad=coef[:K]; H=np.zeros((K,K)); i=K
for a in range(K):
    for b in range(a,K):
        if a==b: H[a,a]=-2*coef[i]
        else: H[a,b]=H[b,a]=-coef[i]
        i+=1
q=lambda w: grad@w-0.5*w@H@w
print("quad at P9 %.1f (true %.1f), at RAY %.1f (true %.1f) e-6"%(q(np.r_[np.ones(7),np.zeros(K-7)])*1e6,(auc_fast(z9)-A0)*1e6,q(wray)*1e6,f(wray)*1e6))
print("\n%-7s %9s %9s %9s %8s %9s | marginal at RAY: a-Hw"%("dir","a_val","c_val","f(1)","s*_val","f(s*)"))
gR=grad-H@wray
for k in range(K):
    a=grad[k]*1e6; c=0.5*H[k,k]*1e6
    print("%-7s %9.1f %9.1f %9.1f %8.2f %9.1f | %8.1f"%(names[k],a,c,a-c,a/(2*c),a*a/(4*c),gR[k]*1e6))
with np.printoptions(precision=0,suppress=True,linewidth=220): print("c matrix e-6\n",0.5*H*1e6)
ev=np.arange(N).reshape(E,10); npub=15882; B=100
def unit_resp(seed):
    r=np.random.default_rng(seed); idx=ev[r.choice(E,npub,replace=False)].ravel(); yy=y[idx]; p=yy==1; m1=p.sum(); m0=len(idx)-m1
    def au(s):
        o=np.argsort(s,kind="stable"); rr=np.empty(len(s)); rr[o]=np.arange(1,len(s)+1); return (rr[p].sum()-m1*(m1+1)/2)/(m1*m0)
    b=au(base[idx]); bR=au(base[idx]+Dm[idx]@wray)
    return np.array([au(base[idx]+Dm[idx,k])-b for k in range(K)]+[bR-b]+[au(base[idx]+Dm[idx]@wray+0.5*Dm[idx,k])-bR for k in range(K)])
t=time.time()
with Pool(4) as p: R=np.array(p.map(unit_resp,range(B)))
print("boot %.0fs\npublic-size sd (e-6): f(1) from P5 | f(+0.5) on top of RAY"%(time.time()-t))
for k in range(K): print("%-7s %6.1f (mean %7.1f) | %6.1f (mean %6.1f)"%(names[k],R[:,k].std()*1e6,R[:,k].mean()*1e6,R[:,K+1+k].std()*1e6,R[:,K+1+k].mean()*1e6))
print("RAY: sd %.1f mean %.1f"%(R[:,K].std()*1e6,R[:,K].mean()*1e6))
np.savez(OUT,names=np.array(names),grad=grad,H=H,pts=pts,fv=fv,boot=R,wray=wray)
