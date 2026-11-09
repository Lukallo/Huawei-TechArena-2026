import numpy as np, time
from sklearn.metrics import roc_auc_score
z=np.load('data/train.npz'); r_ev=z['r_ev']; r_click=z['r_click']; e_user=z['e_user']; e_ts=z['e_ts']
n_ev=len(e_user)
hc=np.bincount(r_ev, weights=r_click, minlength=n_ev)>0
print('events',n_ev,'has-click',hc.mean())
# events are in file order? check e_ts sorted
print('ts sorted:', np.all(np.diff(e_ts)>=0))
# within-minute rank
idx=np.arange(n_ev)
uniq, start, cnt = np.unique(e_ts, return_index=True, return_counts=True)
grp_start=np.repeat(start,cnt); grp_cnt=np.repeat(cnt,cnt)
rank=(idx-grp_start); nrank=np.where(grp_cnt>1,(rank)/(np.maximum(grp_cnt-1,1)),0.5)
m=grp_cnt>1
print('events in multi-event minutes',m.sum(), 'AUC has-click vs within-minute nrank', roc_auc_score(hc[m],nrank[m]), 'vs raw rank', roc_auc_score(hc[m],rank[m]))
# first vs last in minute
print('has-click first-in-minute',hc[m&(rank==0)].mean(),'last-in-minute',hc[m&(rank==grp_cnt-1)].mean(),'middle',hc[m&(rank>0)&(rank<grp_cnt-1)].mean())
# per-user consistency of nrank: is within-minute order a hidden user index?
# compare users' mean nrank between odd and even events (split-half)
order=np.argsort(e_user,kind='stable'); u_sorted=e_user[order]
ub,us,uc=np.unique(u_sorted,return_index=True,return_counts=True)
rng=np.random.default_rng(0)
A=[];B=[];R=[];Hc=[]
for u,s,c in zip(ub,us,uc):
    if c<6: continue
    ev=order[s:s+c]; ev=ev[m[ev]]
    if len(ev)<6: continue
    v=nrank[ev]; h=hc[ev]
    A.append(v[0::2].mean()); B.append(v[1::2].mean()); R.append(h.mean()); Hc.append(h[1::2].mean())
A=np.array(A);B=np.array(B);R=np.array(R)
from scipy.stats import spearmanr
print('users',len(A),'split-half corr of user mean within-minute nrank:',np.corrcoef(A,B)[0,1], ' vs user has-click rate:',spearmanr(A,R).correlation)
# same-user adjacency: are consecutive events of the same user adjacent in file within a minute? (user index sorting)
# check if within a minute the e_user sequence is sorted
inc=np.diff(e_user)
same_min=np.diff(e_ts)==0
print('frac within-minute consecutive pairs with increasing user id', (inc[same_min]>0).mean())
# item-side: does rank in minute correlate with slate popularity? skip.
