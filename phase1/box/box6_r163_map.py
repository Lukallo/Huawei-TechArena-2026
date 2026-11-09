#!/usr/bin/env python3
"""R163 box6: map the 12-h frame cache rows onto the 24-h input stack (expo/G6/L14) with a floor-day rule.
12-h block b (1..6, cuts d1..d3.5) uses the 24-h copy whose frame day <= floor((b+1)/2) (latest such copy).
Rows with no safe copy are dropped (1.85%). Writes a pruned cache dir + EXPO_TR/EXPO_VA arrays."""
import os, shutil, numpy as np
C='box/work/i2c_r18g_s12/'; O='box/work/i2c_r18g/'; W='box/work/i2c_r18g_s12k/'
O10='box/work/osp_r10/'
T=np.load('data/train.npz'); ets=T['e_ts'][T['r_ev']]
def blocks(R):
    e=ets[R]; starts=np.r_[0,np.flatnonzero(np.diff(e)<0)+1]; b=np.zeros(len(R),int)
    for i,s in enumerate(starts): b[s:]=i+1
    return b,starts
R12=np.load(C+'v_Rtr.npy'); b12,_=blocks(R12); R24=np.load(O+'v_Rtr.npy'); b24,_=blocks(R24)
from collections import defaultdict
d=defaultdict(list)
for p,(r,day) in enumerate(zip(R24,b24)): d[int(r)].append((int(day),int(p)))
pos=np.full(len(R12),-1,np.int64)
for b in range(1,7):
    m=np.flatnonzero(b12==b); D=(b+1)//2
    for j in m:
        opts=[p for day,p in d[int(R12[j])] if day<=D]
        if opts: pos[j]=max(opts)  # latest safe day (positions appended in day order)
keep=pos>=0
print('rows',len(R12),'keep',int(keep.sum()),'drop',int((~keep).sum()),'events drop',int((~keep).sum()//10),flush=True)
# event-uniform check
k10=keep.reshape(-1,10); assert (k10.all(1)|(~k10).any(1)).all(), 'non-uniform keep'
ex=np.load(O10+'mx_a_tr.npy',mmap_mode='r'); ev=np.load(O10+'mx_a_va.npy',mmap_mode='r')
print('mx_a_tr',ex.shape,'mx_a_va',ev.shape,flush=True)
os.makedirs(W,exist_ok=True)
for f in ('train.npz','eval.npz','meta.npz'): 
    if not os.path.exists(W+f): os.symlink(os.path.abspath(C+f),W+f)
for f in ('v_Xva.npy','v_yva.npy','v_Rva.npy','v_cols.txt'):
    if not os.path.exists(W+f): os.symlink(os.path.abspath(C+f),W+f)
X=np.load(C+'v_Xtr.npy',mmap_mode='r'); y=np.load(C+'v_ytr.npy')
Xk=np.lib.format.open_memmap(W+'v_Xtr.npy',mode='w+',dtype=np.float32,shape=(int(keep.sum()),X.shape[1]))
step=500000; w=0
for s in range(0,len(R12),step):
    e=min(s+step,len(R12)); kk=keep[s:e]; n=int(kk.sum())
    Xk[w:w+n]=X[s:e][kk]; w+=n
Xk.flush(); del Xk
np.save(W+'v_ytr.npy',y[keep]); np.save(W+'v_Rtr.npy',R12[keep])
E=np.lib.format.open_memmap(W+'expo_tr.npy',mode='w+',dtype=np.float32,shape=(int(keep.sum()),ex.shape[1]))
p=pos[keep]; w=0
for s in range(0,len(p),500000):
    e=min(s+500000,len(p)); E[w:w+(e-s)]=ex[p[s:e]]; w+=e-s
E.flush(); del E
np.save(W+'expo_va.npy',np.asarray(ev))
print('wrote',W,flush=True)
