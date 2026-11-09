#!/usr/bin/env python3
"""R170 box6: C3-origin member inputs [expo | G6 | L14] (mx_a, 156) or [expo | G6] (mx_g6, 86).
L14 blocks use the mg_head FINAL per-day files at the same day cut (fit <= c_d); the C3 test rows use the c3 file
(fit at C3, rows = all events [C3,C4) + first events [C3,C7), superset of the cache Rva). Asserts every key joins."""
import os, numpy as np
C=os.environ['CACHE']; PRE=os.environ.get('PRE','v3_'); L14=os.environ['L14DIR']; MODE=os.environ.get('MODE','mx_a'); OUT=os.environ['OUT']
Rtr=np.load(f'{C}/{PRE}Rtr.npy'); Rva=np.load(f'{C}/{PRE}Rva.npy')
T=np.load('data/train.npz'); ets=T['e_ts'][T['r_ev']]
e=ets[Rtr]; st=np.r_[0,np.flatnonzero(np.diff(e)<0)+1]; blk=np.zeros(len(Rtr),int)
for i,s in enumerate(st): blk[s:]=i+1
nb=len(st); assert np.unique(blk).tolist()==list(range(1,nb+1)),np.unique(blk)
print('blocks',[(d,int((blk==d).sum())) for d in range(1,nb+1)],flush=True)
ex=np.load(f'{C}/expo_val_{PRE}.npz'); g=np.load(os.environ['G6'])
assert len(ex['Ftr'])==len(Rtr) and len(ex['Ate'])==len(Rva),'expo rows'
assert np.array_equal(g['Rtr'],Rtr) and np.array_equal(g['Rte'],Rva),'g6 rows'
def l14(day, keys):
    z=np.load(f'{L14}/mg_head_l14_final_c{day}.npz',allow_pickle=True)
    r=z['rows'].astype(np.int64); o=np.argsort(r); p=np.minimum(np.searchsorted(r[o],keys),len(r)-1)
    assert (r[o][p]==keys).all(), f'l14 day {day}: missing rows'
    return np.asarray(z['X'])[o[p]]
if MODE=='mx_g6':
    Etr=np.hstack([np.asarray(ex['Ftr']),np.asarray(g['Ftr'])]).astype(np.float32)
    Eva=np.hstack([np.asarray(ex['Ate']),np.asarray(g['Ate'])]).astype(np.float32)
else:
    L=np.zeros((len(Rtr),70),np.float32)
    for d in range(1,nb+1):
        m=np.flatnonzero(blk==d); L[m]=l14(d,Rtr[m]); print('l14 block',d,'rows',len(m),flush=True)
    Lte=l14(nb+1,Rva)
    Etr=np.hstack([np.asarray(ex['Ftr']),np.asarray(g['Ftr']),L]).astype(np.float32)
    Eva=np.hstack([np.asarray(ex['Ate']),np.asarray(g['Ate']),Lte]).astype(np.float32)
np.save(OUT+'_tr.npy',Etr); np.save(OUT+'_va.npy',Eva)
print('wrote',OUT,Etr.shape,Eva.shape,flush=True)
