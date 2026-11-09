#!/usr/bin/env python3
"""box6 independent R192 (time-local item exposure, box1 pre-reg 20:23): for target row (event at t, item i),
r = log1p(n_win(i,t)) - log1p(n_pre(i)), n_win = impressions of i in the side's slates with ts in [t-12h,t+12h],
n_pre = i's mean daily impressions in the 3 days before the cut. Arm B = within-event demeaned r. Label-free.
usage: MODE=va|d6|ev python box/box6_r192.py -> box/work/r192/box6_r192_{A,B}_{mode}.npy
"""
import os, numpy as np
MODE=os.environ.get('MODE','va'); OUT='box/work/r192'; os.makedirs(OUT,exist_ok=True)
T=np.load('data/train.npz'); Z=np.load('adx/pool_rg/pool_r6_rg.npz')
ets=T['e_ts'].astype(np.int64); rev=T['r_ev'].astype(np.int64); rit=T['r_item'].astype(np.int64)
DAY=86400; W=12*3600
if MODE=='va':
    CUT=1737676800; ridx=Z['va_rowidx']; tgt_ts=ets[rev[ridx]]; tgt_i=rit[ridx]
    side=np.flatnonzero(ets>=CUT)
elif MODE=='d6':
    CUT=1737849600; ridx=np.load('box5_d6_rows.npy').astype(np.int64); tgt_ts=ets[rev[ridx]]; tgt_i=rit[ridx]
    side=np.flatnonzero(ets>=CUT)
else:
    CUT=1737936000; E=np.load('data/eval.npz',allow_pickle=True)
    pos={r:i for i,r in enumerate(E['r_rowid'])}; Eidx=np.array([pos[r] for r in Z['ev_rowid']])
    tgt_ts=E['e_ts'][E['r_ev'][Eidx]].astype(np.int64); tgt_i=E['r_item'][Eidx].astype(np.int64)
    side=None  # eval slates are the side
# side impressions
if side is not None:
    s_ts=np.repeat(ets[side],10); s_i=rit[rev[side]]
else:
    s_ts=np.repeat(E['e_ts'][E['r_ev']],10).astype(np.int64); s_i=E['r_item'].astype(np.int64)
o=np.argsort(s_i,kind='stable'); s_i=s_i[o]; s_ts=s_ts[o]
b=np.searchsorted(s_i,np.arange(50001))
# pre-cut 3-day daily mean
pre=np.flatnonzero((ets>=CUT-3*DAY)&(ets<CUT)); p_i=rit[rev[pre]]
npre=np.bincount(p_i,minlength=50000).astype(np.float64)/3.0
nwin=np.empty(len(tgt_i),np.float64)
lo=tgt_ts-W; hi=tgt_ts+W
for k,(i,a,c) in enumerate(zip(tgt_i,lo,hi)):
    arr=s_ts[b[i]:b[i+1]]
    nwin[k]=np.searchsorted(arr,c)-np.searchsorted(arr,a)
r=np.log1p(nwin)-np.log1p(npre[tgt_i])
np.save(f'{OUT}/box6_r192_A_{MODE}.npy',r.astype(np.float32))
# within-event demean
u,inv=np.unique(rev[ridx] if MODE!='ev' else E['r_ev'][Eidx],return_inverse=True)
m=np.bincount(inv,weights=r)/np.bincount(inv)
np.save(f'{OUT}/box6_r192_B_{MODE}.npy',(r-m[inv]).astype(np.float32))
print(MODE,'A mean %.4f sd %.4f finite %.4f | B mean %.4f sd %.4f | nwin0 %.3f'%(r.mean(),r.std(),np.isfinite(r).mean(),(r-m[inv]).mean(),(r-m[inv]).std(),(nwin==0).mean()),flush=True)
