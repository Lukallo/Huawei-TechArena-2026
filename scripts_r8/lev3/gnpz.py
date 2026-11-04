import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import g2
from scipy.stats import rankdata, norm
pfx=sys.argv[1]; tag=sys.argv[2]; mode=sys.argv[3] if len(sys.argv)>3 else "rider"; only=sys.argv[4].split(",") if len(sys.argv)>4 and sys.argv[4]!="all" else None
rn=len(sys.argv)>5 and sys.argv[5]=="rn"
T=lambda x: norm.ppf((rankdata(x)-.5)/len(x)) if rn else x
A=np.load(pfx+"_va.npz"); B=np.load(pfx+"_d6.npz")
for k in A.files:
    if only and k not in only: continue
    g2.run(f"{tag}:{k}{'_rn' if rn else ''}",T(A[k]),T(B[k]),mode)
