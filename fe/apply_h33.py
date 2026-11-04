"""Apply both H33 riders to a base: out = probit(rank(base)) + 0.015 z(cap) + 0.010 z(mnlmass), z over each file.
python fe/apply_h33.py BASE CAP MNLMASS OUT"""
import numpy as np, sys
from scipy.stats import rankdata, norm
b,c1,c2=(np.load(f).astype(float) for f in sys.argv[1:4]); zz=lambda a:(a-a.mean())/a.std()
out=norm.ppf((rankdata(b)-.5)/len(b))+0.015*zz(c1)+0.010*zz(c2); np.save(sys.argv[4],out.astype(np.float32)); print('saved',sys.argv[4],len(out))
