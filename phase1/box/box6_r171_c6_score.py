#!/usr/bin/env python3
"""R171 box6: bag a member's C6 seed predictions in box5_d6_rows order, with the C6 row/label asserts.
usage: box6_r171_c6_score.py <name> <cache_dir> <tag> <seeds>"""
import os, sys, hashlib, numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
NAME, CACHE, TAG = sys.argv[1], sys.argv[2], sys.argv[3]; SEEDS = [int(x) for x in sys.argv[4].split(',')]
R = np.load('box5_d6_rows.npy'); assert hashlib.md5(open('box5_d6_rows.npy','rb').read()).hexdigest()[:8] == 'dec258b6'
T = np.load('data/train.npz'); Y = T['r_click'][R].astype(int)
assert np.array_equal(Y, np.load('box5_d6_y.npy').astype(int)), 'labels != box5_d6_y'
V = np.load(f'{CACHE}/d6_Rva.npy'); assert np.array_equal(V, R), 'cache Rva != box5_d6_rows order'
y = np.load(f'{CACHE}/d6_yva.npy'); assert np.array_equal(y.astype(int), Y), 'cache yva != d6 labels'
v = [np.load(f'{CACHE}/d6_{TAG}_va_seed{s}.npy').ravel() for s in SEEDS]
assert all(len(x) == len(R) for x in v)
bag = sum(rankdata(x) for x in v) / (len(v) * len(v[0]))
os.makedirs('box/work/r171/c6', exist_ok=True)
p = f'box/work/r171/c6/{NAME}_c6_va.npy'; np.save(p, bag.astype(np.float32))
print(f'{NAME}: seeds {SEEDS}, {len(bag):,} rows, per-seed {[round(AUC(Y,x),5) for x in v]}, bag {AUC(Y,bag):.5f}, md5 {hashlib.md5(open(p,"rb").read()).hexdigest()}')
