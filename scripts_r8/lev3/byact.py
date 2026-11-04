# Increment of a fixed-weight rider by user-activity group (#events < cut) and by delay, both legs.
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import g2, numpy as np
from scipy.stats import rankdata, norm
H=os.path.dirname(os.path.abspath(__file__)); name=sys.argv[1]; fv,fd,w=sys.argv[2],sys.argv[3],float(sys.argv[4])
L=g2.legs(); bins=[0,2,5,8,13,21,1e9]
for leg,f in (("va",fv),("d6",fd)):
    b,y,ev=L[leg]; c=np.load(f).astype(float); z=(c-c.mean())/c.std(); pb=norm.ppf((rankdata(b)-.5)/len(b)); s=pb+w*z
    a=np.load(os.path.join(H,f"act_{leg}.npy")); ue=np.unique(ev); out=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(a>=lo)&(a<hi); f4=np.random.default_rng(5).integers(0,4,len(ue))[np.searchsorted(ue,ev)]
        ps=sum((g2.fastauc(y[m&(f4==k)],s[m&(f4==k)])-g2.fastauc(y[m&(f4==k)],pb[m&(f4==k)]))>0 for k in range(4))
        out.append(f"[{lo:g},{hi:g}) {(g2.fastauc(y[m],s[m])-g2.fastauc(y[m],pb[m]))*1e5:+.1f} {ps}/4 ({m.mean():.2f})")
    line=f"BYACT {name} {leg} w{w}: "+" ".join(out); print(line,flush=True); open(os.path.join(H,"gates.log"),"a").write(line+"\n")
