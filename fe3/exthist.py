"""Extended history: union of history arrays over all the user's events up to the target (recovers clicks pushed out of the 20-cap,
including warm-up clicks). python fe3/exthist.py VD"""
import sys, numpy as np
from sklearn.metrics import roc_auc_score
VD=int(sys.argv[1]); T0=1737936000-7*86400; CUT=T0+VD*86400; nI=50000; S=np.int64(2**26)
t=dict(np.load('data/train.npz')); ets=t['e_ts']; ho=t['h_off']; hi=t['h_item']; ht=t['h_ts']
hl=np.diff(ho); hev=np.repeat(np.arange(len(hl)),hl); ncut=np.searchsorted(ets,CUT)
ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']; ev=t['r_ev'][ri]; it=t['r_item'][ri].astype(np.int64); u=t['e_user'][ev].astype(np.int64)
# all (user,item,ts) history clicks visible in events up to and including target events (targets are users' first post-cutoff)
m=(hev<ncut)|np.isin(hev,np.unique(ev))
uk=t['e_user'][hev[m]].astype(np.int64); key=np.unique(np.stack([uk,hi[m].astype(np.int64),ht[m]],1),axis=0)
# per (user,item): count of distinct clicks, last ts
ui=key[:,0]*S+key[:,1]; uu,first,cnt=np.unique(ui,return_index=True,return_counts=True)
last=np.maximum.reduceat(key[:,2],first)
# current-history (target event) set
cur=np.unique(np.repeat(ev[::10],1)); ck=[]
mk=np.isin(hev,np.unique(ev)); curk=np.unique(t['e_user'][hev[mk]].astype(np.int64)*S+hi[mk]); curc=np.unique(t['e_user'][hev[mk]].astype(np.int64)*S+hi[mk],return_counts=True)
q=u*S+it; p=np.searchsorted(uu,q); p[p>=len(uu)]=0; found=uu[p]==q
ext_cnt=np.where(found,cnt[p],0); ext_last=np.where(found,(ets[ev]-last[p])/3600.,np.nan)
pc=np.searchsorted(curc[0],q); pc[pc>=len(curc[0])]=0; cur_cnt=np.where(curc[0][pc]==q,curc[1][pc],0)
y=t['r_click'][ri]
old=(ext_cnt>0)&(cur_cnt==0); print('rows cand in ext only',old.sum(),'ctr',y[old].mean().round(4),'| in cur',(cur_cnt>0).sum(),'ctr',y[cur_cnt>0].mean().round(4),'| none ctr',y[ext_cnt==0].mean().round(4))
print('extra clicks beyond cur', (ext_cnt-cur_cnt).sum(), 'rows with ext>cur', (ext_cnt>cur_cnt).sum(), 'ctr', y[ext_cnt>cur_cnt].mean().round(4))
np.save(f'fe3/eh_old_d{VD}.npy',old.astype(np.float32)); np.save(f'fe3/eh_extra_d{VD}.npy',np.log1p(ext_cnt-cur_cnt).astype(np.float32))
np.save(f'fe3/eh_cnt_d{VD}.npy',np.log1p(ext_cnt).astype(np.float32))
