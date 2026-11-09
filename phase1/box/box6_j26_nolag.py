#!/usr/bin/env python3
"""box6 F2 follow-up: J26 K20a (features-only 11-way MNL slate net, 8 epochs, last epoch) with the two lag
columns DROPPED (hrs_since_cut idx 0, u_since_last_imp_h idx 12) from the K20 cache, same expo/G6/L14 branch.
LEG=va|d6|ev SEED=s NT=10 python box/box6_j26_nolag.py -> box/work/f2/{TAG}_{leg}_seed{s}.npy
"""
import os, sys, json, time
import numpy as np
LEG = os.environ['LEG']; SEED = int(os.environ.get('SEED', '0')); OUT = os.environ.get('OUT', 'box/work/f2')
os.makedirs(OUT, exist_ok=True)
P = {
 'va': dict(DATA='box/work/i2c_r18g', PRE='v_', TR='box/work/osp_r10/mx_a_tr.npy', TE='box/work/osp_r10/mx_a_va.npy', RTE='Rva', DTE='train'),
 'd6': dict(DATA='box/work/i2c_r18g_d6', PRE='d6_', TR='box/work/osp_r10/mx_a_d6tr.npy', TE='box/work/osp_r10/mx_a_d6va.npy', RTE='Rva', DTE='train'),
 'ev': dict(DATA='box/work/i2c_r18g', PRE='final_', TR='box/work/osp_r10/mx_a_ftr.npy', TE='box/work/osp_r10/mx_a_fev.npy', RTE='Rev', DTE='eval'),
}[LEG]
os.environ['DATA_DIR'] = P['DATA']; os.environ['CACHE_PRE'] = P['PRE']; os.environ['LOSS'] = 'mnl'
os.environ['SEED'] = str(SEED); os.environ['N_THREADS'] = os.environ.get('NT', '10')
sys.argv = ['r5b_slatenet_expo.py', 'val']; sys.path.insert(0, '.')
import importlib.util
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('f2sn', os.path.join(ROOT, 'r5b_slatenet_expo.py'))
sn = importlib.util.module_from_spec(spec); spec.loader.exec_module(sn)
T = sn.T; Ed = sn.E
t0 = time.time(); say = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
DATA, PRE = P['DATA'], P['PRE']
Xtr = np.load(f'{DATA}/{PRE}Xtr.npy', mmap_mode='r'); ytr = np.load(f'{DATA}/{PRE}ytr.npy'); Rtr = np.load(f'{DATA}/{PRE}Rtr.npy')
Xte = np.load(f'{DATA}/{PRE}Xva.npy' if LEG != 'ev' else f'{DATA}/{PRE}Xev.npy', mmap_mode='r')
Rte = np.load(f'{DATA}/{PRE}{P["RTE"]}.npy'); Etr = np.load(P['TR'], mmap_mode='r'); Ete = np.load(P['TE'], mmap_mode='r')
keep = np.ones(Xtr.shape[1], bool); keep[[0, 12, 22, 23, 24, 28]] = False
print(f'{LEG} seed {SEED}: drop {int((~keep).sum())} lag cols -> {int(keep.sum())} cols; train {len(Xtr):,} rows', flush=True)
Xa, stats = sn.prep(np.asarray(Xtr[:, keep])); Xb, _ = sn.prep(np.asarray(Xte[:, keep]), stats)
Ea, es = sn.prep(Etr); Eb, _ = sn.prep(Ete, es)
tra = sn.event_tensors(T, Rtr, Xa, Ea)
te = sn.event_tensors(Ed if LEG == 'ev' else T, Rte, Xb, Eb)
model, _ = sn.train(tra, ytr, epochs=int(os.environ.get('EPOCHS', '8')))
p = sn.predict(model, te).astype(np.float32)
from sklearn.metrics import roc_auc_score as AUC
if LEG in ('va','d6'):
    yte = np.load(f'{DATA}/{PRE}yva.npy').astype(int)
    say(f'{LEG} seed {SEED}: score AUC {AUC(yte, p):.5f}')
else:
    say(f'{LEG} seed {SEED}: scored {len(p):,} rows (no labels)')
np.save(f'{OUT}/{os.environ.get("TAG","box6_j26k24r18g_nolag")}_{LEG}_seed{SEED}.npy', p)
say('J26_NOLAG_DONE')
