#!/usr/bin/env python3
"""R170: bag the r84 C3 seeds (already mapped to box3_c3_rows order) into box6_r84s4_c3_va.npy."""
import hashlib, numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
v=[np.load(f'box/work/r84_c3/r84c3r84_c3_seed{s}.npy').ravel() for s in range(4)]
Y=np.load('box3_c3_y.npy'); R=np.load('box3_c3_rows.npy')
assert len(v[0])==len(R)==349120 and hashlib.md5(open('box3_c3_rows.npy','rb').read()).hexdigest()[:8]=='a75a00e6'
bag=sum(rankdata(x) for x in v)/(4*len(v[0]))
p='box/work/r170/c3/box6_r84s4_c3_va.npy'; np.save(p,bag.astype(np.float32))
print('box6_r84s4 C3 bag:',[round(AUC(Y,x),5) for x in v],'bag %.5f'%AUC(Y,bag),'md5',hashlib.md5(open(p,'rb').read()).hexdigest())
