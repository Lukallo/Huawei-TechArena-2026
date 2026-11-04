"""fm-bomb-4 stats: P5 decomposition on val (C4 pool), slate duplicates, cold-item shares val vs eval. Label-free except val y."""
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
T0=1737331200; D=86400; C4=T0+4*D; C7=T0+7*D
z=np.load('/home/reddy/fm_pool/pool_r6_rg.npz'); y=z['y_va'].astype(int); ri=z['va_rowidx']
p5=np.load('/home/reddy/fm_p5/box2_PROBE_P5_va.npy').astype(float)
T=np.load('data/train.npz'); E=np.load('data/eval.npz')
print('P5 global',AUC(y,p5))
Y=y.reshape(-1,10); S=p5.reshape(-1,10); hc=Y.sum(1)
print('has-click rate',hc.mean())
# within
sp=S[hc==1][Y[hc==1]==1]; Sw=S[hc==1]
print('within',((Sw<sp[:,None]).sum(1)/9).mean())
# event-level: AUC of max / lse for has-click
lse=np.log(np.exp(S-S.max(1,keepdims=True)).sum(1))+S.max(1)
print('event AUC lse',AUC(hc,lse),'max',AUC(hc,S.max(1)),'mean',AUC(hc,S.mean(1)))
# P5 replacing within-event: global AUC with oracle event / oracle within
ev=T['r_ev'][ri]; dh=(T['e_ts'][ev[::10]]-C4)/3600
for lo,hi in [(0,12),(12,24),(24,48),(48,72)]:
    m=(dh>=lo)&(dh<hi); mr=np.repeat(m,10)
    print(f'horizon {lo}-{hi}h events {m.sum()} hc {hc[m].mean():.4f} meanP5 {S[m].mean():.3f} AUC {AUC(y[mr],p5[mr]):.5f} evAUC {AUC(hc[m],lse[m]):.5f}')
# duplicates within slates
for nm,Z in [('train',T),('eval',E)]:
    it=Z['r_item'].reshape(-1,10); s=np.sort(it,1); print(nm,'slates with dup item',(s[:,1:]==s[:,:-1]).any(1).mean())
# cold items: impressions before cut
def imps(cut):
    m=T['e_ts'][T['r_ev']]<cut; return np.bincount(T['r_item'][m],minlength=int(np.load('data/meta.npz')['n_items'])+1)
i4=imps(C4); i7=imps(C7)
va_it=T['r_item'][ri]; ev_it=E['r_item']
for nm,c,it in [('val',i4,va_it),('eval',i7,ev_it)]:
    n=c[it]; print(nm,'item imps 0:',(n==0).mean(),' 1-20:',((n>=1)&(n<=20)).mean(),' 21-100:',((n>20)&(n<=100)).mean(),' >100:',(n>100).mean())
