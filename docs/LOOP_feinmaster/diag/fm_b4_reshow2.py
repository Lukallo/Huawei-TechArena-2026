"""fm-bomb-4: re-show policy. Per train slate: # items in the user's known click log before the event vs known log size,
split by whether the user's earliest event history is full (20 -> invisible older warm-up clicks exist)."""
import numpy as np
T=dict(np.load('data/train.npz')); NI=int(np.load('data/meta.npz')['n_items'])+2
eu=T['e_user']; ets=T['e_ts']; off=T['h_off']; L=np.diff(off)
fl=np.load('data/fm_b4_reshow_flags.npy'); ever=fl[1].astype(bool)
rev=T['r_ev']; y=T['r_click']
nrep=np.bincount(rev,weights=ever,minlength=len(eu))
# known log size before event: distinct clicked items known: approx = number of distinct items in union of earlier histories+own; use cumulative clicks
oe=np.lexsort((ets,eu)); fst=np.r_[True,eu[oe][1:]!=eu[oe][:-1]]
firstev=np.zeros(int(eu.max())+1,np.int64); firstev[eu[oe][fst]]=oe[fst]
full=(L[firstev]==20)[eu]
# log size: history length at first event + train clicks of the user before this event
hc=np.bincount(rev,weights=y,minlength=len(eu))
cum=np.zeros(len(eu)); s=0
cs=np.cumsum(hc[oe]); grpstart=np.maximum.accumulate(np.where(fst,np.arange(len(oe)),0))
before=cs-hc[oe]-np.where(grpstart>0,cs[grpstart-1],0)
cum[oe]=before
logn=L[firstev][eu]+cum
for f in [False,True]:
    m=full==f
    print('earliest hist full' if f else 'earliest hist not full','events',m.sum())
    for lo,hi in [(0,1),(1,3),(3,6),(6,11),(11,21),(21,41),(41,1000)]:
        mm=m&(logn>=lo)&(logn<hi)
        if mm.sum()<200: continue
        print(f'   log {lo}-{hi}: events {mm.sum():7d} repeats/slate {nrep[mm].mean():.4f}  per log item {(nrep[mm]/np.maximum(logn[mm],1)).mean():.5f} hc {hc[mm].mean():.4f}')
