"""fm-bomb-4: re-show mechanism. For train rows: is the item in the event's own history (latest 20 clicks),
in the user's older click log only (clicks before the history window), or never clicked. Click rates per class and
by history position. Uses train labels only as a descriptive (no gate)."""
import numpy as np, time
t=time.time()
T=np.load('data/train.npz')
eu=T['e_user']; ets=T['e_ts']; off=T['h_off']; hi=T['h_item']; hts=T['h_ts']
NI=int(np.load('data/meta.npz')['n_items'])+2
rev=T['r_ev']; rit=T['r_item'].astype(np.int64); y=T['r_click']
# all (user,item) known clicks with time: union of history entries + train clicks
L=np.diff(off); hu=np.repeat(eu,L).astype(np.int64)
k_all=hu*NI+hi; 
# first click time of (user,item) from union of histories
kk=np.concatenate([k_all, (T['r_user'][y==1].astype(np.int64)*NI+rit[y==1])])
tt=np.concatenate([hts, ets[rev[y==1]]])
o=np.lexsort((tt,kk)); kk,tt=kk[o],tt[o]
first=np.r_[True,kk[1:]!=kk[:-1]]; kf,tf=kk[first],tt[first]
rk=T['r_user'].astype(np.int64)*NI+rit
pos=np.searchsorted(kf,rk); pos=np.minimum(pos,len(kf)-1)
ever=(kf[pos]==rk)&(tf[pos]<ets[rev])   # clicked before this event
# in own history?
ownk=np.repeat(np.arange(len(eu)),L)  # event of each hist entry
hk=ownk.astype(np.int64)*NI+hi
rowk=rev.astype(np.int64)*NI+rit
inown=np.isin(rowk,hk)
hl=L[rev]
print('rows',len(y),'base ctr',y.mean())
for nm,m in [('in own hist',inown),('clicked before, not in own hist',ever&~inown),('never clicked before',~ever)]:
    print(f'{nm:35s} share {m.mean():.5f} ctr {y[m].mean():.4f}')
m=ever&~inown
print('  of which own hist full (20):',(hl[m]==20).mean())
# position in own history (0 = newest)
print('time',time.time()-t)
# ---- part 2: items shown to the same user before (any earlier train event), not in the known click log before now
ru=T['r_user'].astype(np.int64); uk=ru*NI+rit; rt=ets[rev]
o=np.lexsort((rt,uk)); uks=uk[o]; rts=rt[o]
same=np.r_[False,uks[1:]==uks[:-1]]
prev_shown=np.zeros(len(y),bool); prev_shown[o[same & (rts>np.r_[0,rts[:-1]])]]=True
# number of previous showings
grp=np.cumsum(~same); start=np.r_[0,np.flatnonzero(~same)[1:]] if False else None
nprev=np.zeros(len(y),np.int32); 
idx=np.arange(len(uks)); fstart=np.maximum.accumulate(np.where(~same,idx,0)); nprev[o]=idx-fstart
for nm,m in [('shown before & known-clicked before',prev_shown&ever),('shown before & NOT clicked-known',prev_shown&~ever),('not shown before & not clicked',~prev_shown&~ever)]:
    print(f'{nm:40s} share {m.mean():.5f} ctr {y[m].mean():.4f} n {m.sum()}')
m=prev_shown&~ever
for k in [1,2,3]:
    mm=m&(nprev==k) if k<3 else m&(nprev>=3); print(f'   nprev {k}: n {mm.sum()} ctr {y[mm].mean():.4f}')
# by whether user's earliest visible history is full (invisible older clicks possible)
fe=np.full(int(eu.max())+1,np.iinfo(np.int64).max); np.minimum.at(fe,eu,ets)
firstev=np.zeros(int(eu.max())+1,np.int64); 
oe=np.lexsort((ets,eu)); fst=np.r_[True,eu[oe][1:]!=eu[oe][:-1]]; firstev[eu[oe][fst]]=oe[fst]
full=L[firstev]==20
fu=full[T['r_user']]
for nm,mm in [('user earliest hist full',fu),('not full',~fu)]:
    a=m&mm; print(f'   {nm}: n {a.sum()} ctr {y[a].mean():.4f}')
np.save('data/fm_b4_reshow_flags.npy',np.stack([prev_shown,ever,inown]).astype(np.int8))
print('time',time.time()-t)
