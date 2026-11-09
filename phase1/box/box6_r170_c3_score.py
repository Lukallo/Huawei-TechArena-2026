#!/usr/bin/env python3
"""R170 box6: bag a member's C3 seed predictions and map them onto box3_c3_rows (a75a00e6 order), assert labels."""
import os, sys, hashlib, numpy as np
from scipy.stats import rankdata
NAME=sys.argv[1]; CACHE=sys.argv[2]; TAG=sys.argv[3]; SEEDS=[int(x) for x in sys.argv[4].split(',')]
V=np.load(f'{CACHE}/v3_Rva.npy'); y=np.load(f'{CACHE}/v3_yva.npy')
R=np.load('box3_c3_rows.npy'); Y=np.load('box3_c3_y.npy')
assert hashlib.md5(open('box3_c3_rows.npy','rb').read()).hexdigest()[:8]=='a75a00e6'
assert hashlib.md5(open('box3_c3_y.npy','rb').read()).hexdigest()[:8]=='69228ea1'
pos={int(r):j for j,r in enumerate(V)}
miss=[int(r) for r in R if int(r) not in pos]
assert not miss, f'{len(miss)} c3 rows missing from the cache Rva'
idx=np.array([pos[int(r)] for r in R])
assert np.array_equal(y[idx].astype(int),Y.astype(int)), 'cache labels != box3_c3_y at the mapped rows'
v=[np.load(f'{CACHE}/v3_{TAG}_va_seed{s}.npy').ravel() for s in SEEDS]
bag=sum(rankdata(x) for x in v)/(len(v)*len(v[0]))
out=bag[idx].astype(np.float32)
os.makedirs('box/work/r170/c3',exist_ok=True)
p=f'box/work/r170/c3/{NAME}_c3_va.npy'; np.save(p,out)
print(f'{NAME}: seeds {SEEDS}, {len(out):,} rows, md5 {hashlib.md5(open(p,"rb").read()).hexdigest()}, mean {out.mean():.5f}')
