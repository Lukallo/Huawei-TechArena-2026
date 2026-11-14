"""How good is the top smoothed-CTR item really? Rank on days 1-2, read raw day-3 CTR (unbiased), relative to the day-3 mean.
Also fit the beta-binomial prior strength by ML, and the same ratio for 'items a user clicked on days 1-2' (shown to OTHER users on day 3)."""
import pandas as pd, numpy as np
from scipy.special import betaln
from scipy.optimize import minimize_scalar
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
f=pd.read_parquet(D+'feedback_long.parquet'); T0=1736121600; day=(f.timestamp-T0)//86400
a=f[day<2].groupby('itemID').clicked.agg(s='sum',n='size'); b=f[day==2].groupby('itemID').clicked.agg(s3='sum',n3='size')
m=a.join(b,how='inner'); p12=a.s.sum()/a.n.sum(); p3=b.s3.sum()/b.n3.sum(); print('mean CTR d12 %.4f d3 %.4f'%(p12,p3))
def fit(s,n,p):
    r=minimize_scalar(lambda la:-(betaln(s+p*np.exp(la),n-s+(1-p)*np.exp(la))-betaln(p*np.exp(la),(1-p)*np.exp(la))).sum(),bounds=(0,8),method='bounded'); return np.exp(r.x)
A12=fit(a.s.values,a.n.values,p12); allg=f.groupby('itemID').clicked.agg(s='sum',n='size'); Aall=fit(allg.s.values,allg.n.values,allg.s.sum()/allg.n.sum())
print('ML beta-binomial prior strength: days1-2 A=%.1f ; all data A=%.1f'%(A12,Aall))
rng=np.random.default_rng(0)
for A in (5,20,A12,100):
    m['r']=(m.s+p12*A)/(m.n+A); o=m.sort_values('r',ascending=False)
    for K in (1,5,20,100):
        t=o.head(K); ratio=t.s3.sum()/t.n3.sum()/p3
        bs=[]; 
        for i in range(300):
            tt=t.sample(K,replace=True,random_state=i); bs.append(tt.s3.sum()/max(tt.n3.sum(),1)/p3)
        print('rank prior A=%5.1f top-%3d: predicted ratio %.2f ; day-3 raw CTR ratio to mean %.2f (SE %.2f, n imps %d)'%(A,K,t.r.mean()/p12,ratio,np.std(bs) if K>1 else np.sqrt(max(t.s3.sum(),1))/t.n3.sum()/p3,t.n3.sum()))
# items clicked by users on days 1-2: their day-3 CTR among fresh exposures (other users / no prior exposure)
f=f.sort_values(['user_id','timestamp']); f['k']=f.groupby(['user_id','itemID']).cumcount()
ck=f[(day<2)&(f.clicked==1)].groupby('itemID').size().rename('nclk')
d3=f[(day==2)&(f.k==0)].join(ck,on='itemID'); 
print('click-weighted day-3 fresh CTR ratio of items clicked on d1-2: %.2f'%((d3.groupby('itemID').agg(c=('clicked','mean'),w=('nclk','first')).dropna().pipe(lambda z:(z.c*z.w).sum()/z.w.sum()))/p3))
# best-clicked-per-user item (rank by d12 smoothed, A=20): day-3 ratio
m['r']=(m.s+p12*20)/(m.n+20); uc=f[(day<2)&(f.clicked==1)].join(m[['r','s3','n3']],on='itemID').dropna().sort_values('r',ascending=False).drop_duplicates('user_id')
print('per-user best-clicked item: day-3 raw CTR ratio %.2f (pooled over %d users; includes the mechanical d12 selection only)'%(uc.s3.sum()/uc.n3.sum()/p3,len(uc)))
