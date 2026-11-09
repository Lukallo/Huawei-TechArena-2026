#!/usr/bin/env python3
"""R166 box6 d6 inputs: [expo(51) | g6x(35) | L14(70)] for the VAL_DAY=6 K24 cache, same column order as the val mx_a.
L14 comes from mg_head's per-day FINAL files (same cfg/names as val), features as of day cut <= frame cut; the d6 test
rows use the c6 file (features as of C6). Asserts every key joins."""
import os, numpy as np
C='box/work/i2c_r18g_d6'; O='box/work/osp_r10'; L14='/home/dcvetkovic/work/perftest/box6_jobs/j18k24/data_l15/l14'
T=np.load('data/train.npz'); ets=T['e_ts'][T['r_ev']]
Rtr=np.load(f'{C}/d6_Rtr.npy'); Rte=np.load(f'{C}/d6_Rva.npy')
e=ets[Rtr]; starts=np.r_[0,np.flatnonzero(np.diff(e)<0)+1]; blk=np.zeros(len(Rtr),int)
for i,s in enumerate(starts): blk[s:]=i+1
assert np.unique(blk).tolist()==[1,2,3,4,5], f'd6 cache blocks {np.unique(blk).tolist()} != 1..5'
assert (starts%10==0).all(), 'a d6 block does not start on an event boundary'
for d in range(1,6):
    bb=blk==d; assert bb.sum()%10==0 and (bb[::10].sum()==bb.sum()//10), f'block {d} not event-aligned'
print('blocks',[(d,int((blk==d).sum())) for d in np.unique(blk)],flush=True)
ex=np.load(f'{C}/expo_val_d6_.npz'); g=np.load(f'{O}/g6x_d6.npz')
assert len(ex['Ftr'])==len(Rtr) and len(ex['Ate'])==len(Rte), 'expo rows'
assert np.array_equal(g['Rtr'],Rtr) and np.array_equal(g['Rte'],Rte), 'g6 rows'
def l14(day, keys):
    z=np.load(f'{L14}/mg_head_l14_final_c{day}.npz',allow_pickle=True)
    r=z['rows'].astype(np.int64); o=np.argsort(r); p=np.minimum(np.searchsorted(r[o],keys),len(r)-1)
    assert (r[o][p]==keys).all(), f'l14 day {day}: missing rows'
    return np.asarray(z['X'])[o[p]]
L=np.zeros((len(Rtr),70),np.float32)
for d in range(1,6):
    m=np.flatnonzero(blk==d); L[m]=l14(d,Rtr[m]); print('l14 block',d,'rows',len(m),flush=True)
Lte=l14(6,Rte)
Etr=np.hstack([np.asarray(ex['Ftr']),np.asarray(g['Ftr']),L]).astype(np.float32)
Eva=np.hstack([np.asarray(ex['Ate']),np.asarray(g['Ate']),Lte]).astype(np.float32)
assert Etr.shape[1]==156 and Eva.shape[1]==156,(Etr.shape,Eva.shape)
np.save(f'{O}/mx_a_d6tr.npy',Etr); np.save(f'{O}/mx_a_d6va.npy',Eva)
print('wrote',Etr.shape,Eva.shape,flush=True)
