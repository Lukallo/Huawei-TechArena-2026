import sys; sys.path.insert(0,'box'); import numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, ks_2samp
pr=lambda x: ndtri(rankdata(x)/(len(x)+1))
E=np.load('data/eval.npz'); rid=E['r_rowid'].astype(str); rev=E['r_ev']; Z=np.load('adx/pool_rg/pool_r6_rg.npz')
P5=pd.read_csv('vin/dl/box2_PROBE_P5.csv').set_index('rowid').iloc[:,0].reindex(rid).values
P10=pd.read_csv('vin/dl/box2_PROBE_P10.csv').set_index('rowid').iloc[:,0].reindex(rid).values
print('NaN after rowid map:',np.isnan(P5).sum(),np.isnan(P10).sum(),'| eval.npz rows grouped in 10-runs:',(np.diff(rev.reshape(-1,10),axis=1)==0).all())
j=np.load('vin/dl/box1_j6n16_ev.npy').astype(float).ravel()
d=pr(P10)-pr(P5)
em=lambda x: np.bincount(rev,x)/np.bincount(rev)
print('J6 ev: event-mean |max| under eval.npz grouping %.2e (should be ~0 if in eval.npz order); mean %.3f sd %.3f'%(np.abs(em(j)).max(),j.mean(),j.std()))
print('increment d = pr(P10)-pr(P5): sd %.5f, per-event mean sd %.6f, between-share of var %.4f'%(d.std(),em(d).std(),em(d)[rev].var()/d.var()))
print('corr(d, J6 ev as eval.npz order) %.4f | within part corr %.4f'%(np.corrcoef(d,j)[0,1],np.corrcoef(d-em(d)[rev],j)[0,1]))
# alt hypothesis: J6 file in pool ev_rowid order
pos={r:i for i,r in enumerate(Z['ev_rowid'].astype(str))}; m=np.array([pos[r] for r in rid])
ja=j[m]; print('if J6 were in POOL order: corr(d, J6 remapped) %.4f, event-mean |max| %.2e'%(np.corrcoef(d,ja)[0,1],np.abs(em(ja)).max()))
c=np.linalg.lstsq(np.column_stack([j,np.ones(len(j))]),d,rcond=None)[0][0]; print('recovered coef of J6 in pr(P10)-pr(P5): %.5f (expected 0.025 x c, c ~ 0.77-0.79 -> ~0.019-0.020)'%c)
# by-day support
T=np.load('data/train.npz'); dv=((T['e_ts'][T['r_ev'][Z['va_rowidx']]]-1737676800)//86400).astype(int); de=((E['e_ts'][rev]-1737936000)//86400).astype(int)
v=np.load('vin/dl/box1_j6n16_va.npy').astype(float).ravel()
w=lambda x,dd,k: x.reshape(-1,10).std(1)[dd[::10]==k].mean()
print('J6 within-sd by day: val',' '.join('%.3f'%w(v,dv,k) for k in range(3)),'| ev',' '.join('%.3f'%w(j,de,k) for k in range(7)),'| KS va/ev %.4f'%ks_2samp(v,j).statistic)
print('d by eval day: within-sd',' '.join('%.4f'%w(d,de,k) for k in range(7)),'| event-mean sd',' '.join('%.5f'%em(d)[(de[::10]==k).repeat(1)[:0].size or 0:0].std() if False else '%.5f'%em(d)[np.unique(rev)[(E['e_ts'][np.unique(rev)]-1737936000)//86400==k]].std() for k in range(7)))
