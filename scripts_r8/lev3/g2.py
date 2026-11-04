"""Two-leg gate: val (base P5, pool va order) and d6 (base lev2_d6base, box5_d6_rows order).
python g2.py NAME VA.npy D6.npy [rider|family]  -> one line to stdout and lev2/gates.log"""
import sys, time, numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score
R="C:/Users/Adarsh Arun/Downloads/Huawei-TechArena-2026/"
_c={}
def legs():
    if not _c:
        z=np.load(R+"data/r8/pool_r6_rg.npz"); T=np.load(R+"data/train.npz")
        _c['va']=(np.load(R+"data/r8/box2_PROBE_P5_va.npy").astype(float), z["y_va"].astype(int), T["r_ev"][z["va_rowidx"]])
        _c['d6']=(np.load(R+"data/r8/d6/lev2_d6base_v3.npy").astype(float), np.load(R+"data/r8/d6/box5_d6_y.npy").astype(int), np.load(R+"data/r8/d6/lev2_d6_ev.npy"))
    return _c
WT=None
def fastauc(y,s,wt=None):
    if wt is None:
        r=np.empty(len(s)); r[np.argsort(s)]=np.arange(1,len(s)+1); n1=y.sum(); n0=len(y)-n1; return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
    o=np.argsort(s,kind="mergesort"); ss=s[o]; yy=y[o]; ww=wt[o]
    neg=ww*(1-yy); pos=ww*yy; _,st=np.unique(ss,return_index=True); en=np.r_[st[1:],len(ss)]
    cn=np.add.reduceat(neg,st); cp=np.add.reduceat(pos,st); below=np.cumsum(cn)-cn
    return float((cp*(below+0.5*cn)).sum()/(cp.sum()*cn.sum()))
def gate(b,y,ev,c,mode="rider",wt=None):
    c=np.nan_to_num(c.astype(float),nan=np.nanmean(c))
    pb=norm.ppf((rankdata(b)-.5)/len(b))
    if mode=="family":
        pc=norm.ppf((rankdata(c)-.5)/len(c)); W=np.linspace(0,0.6,31); s=lambda w,m:(1-w)*pb[m]+w*pc[m]
    else:
        zc=(c-c.mean())/c.std(); W=np.r_[-np.geomspace(0.25,0.0025,13),0,np.geomspace(0.0025,0.25,13)]; s=lambda w,m:pb[m]+w*zc[m]
    ue=np.unique(ev); d=[]; ws=[]
    for seed in tuple(int(x) for x in __import__("os").environ.get("SEEDS","7,11").split(",")):
        f=np.random.default_rng(seed).integers(0,4,len(ue))[np.searchsorted(ue,ev)]
        for k in range(4):
            tr,te=f!=k,f==k
            A=(lambda m,sc_: fastauc(y[m],sc_)) if wt is None else (lambda m,sc_: fastauc(y[m],sc_,wt[m]))
            sc=[A(tr,s(w,tr)) for w in W]; i=int(np.argmax(sc))
            # refine
            lo=W[max(i-1,0)]; hi=W[min(i+1,len(W)-1)]; W2=np.linspace(lo,hi,9); sc2=[A(tr,s(w,tr)) for w in W2]; w=W2[int(np.argmax(sc2))]
            ws.append(w); d.append(A(te,s(w,te))-A(te,s(0.0,te)))
    d=np.array(d); r=rankdata(c); n1=y.sum(); a=(r[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))
    return d.mean(), int((d>0).sum()), float(np.median(ws)), a
def run(name,va,d6,mode="rider",weighted=True):
    L=legs(); out=[]
    legsl=[("va",va,None),("d6",d6,None)]
    if weighted: legsl.insert(1,("vaW",va,np.load(__file__.replace("g2.py","actw_va.npy"))))
    for leg,col,wt in legsl:
        if col is None: out.append(f"{leg} -"); continue
        b,y,ev=L[leg[:2]]; assert len(col)==len(y),(leg,len(col),len(y))
        m,p,w,a=gate(b,y,ev,col,mode,wt); out.append(f"{leg} {m*1e5:+.2f}e-5 {p}/8 w{w:+.4f} (alone {a:.4f})")
    line=f"{time.strftime('%H:%M')} {name} [{mode}] | "+" | ".join(out)
    print(line,flush=True); open(R+"../../../ADARSH~1/AppData/Local/Temp/claude/C--Users-Adarsh-Arun-Downloads-Huawei-TechArena-2026/a6c77f79-2658-4c67-a075-9306edae804d/scratchpad/lev2/gates.log" if False else __file__.replace("g2.py","gates.log"),"a").write(line+"\n")
    return line
if __name__=="__main__":
    a=sys.argv; mode=a[4] if len(a)>4 else "rider"
    ld=lambda p: None if p=="-" else np.load(p)
    run(a[1],ld(a[2]),ld(a[3]),mode)
