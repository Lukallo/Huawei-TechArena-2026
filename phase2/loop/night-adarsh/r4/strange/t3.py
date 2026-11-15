import numpy as np, pandas as pd, sys
sys.path.insert(0,'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
pd.set_option('display.width',250)
X={r:pd.read_pickle(f'rep_r{r}.pkl') for r in (1,2)}
from replay import R
half=dict(zip(R.user,R.half))
GRID=[(m,d) for m in (0,0.05,0.1,0.2,0.3) for d in (0,0.05,0.1,0.2)]
x2=X[2]; rr=R.set_index('rowid').p_r3.reindex(x2.rowid).values; w=x2.seg.isin(['fav','tie','1click']).values
print('my (0.1,0.1) == p_r3 on warm rows:', np.mean(x2['p_(0.1, 0.1)'].values[w]==rr[w]), 'warm rows',w.sum())
def boot(d,u,den,B=300):
    g=np.bincount(u,weights=d); rng=np.random.default_rng(0); n=len(g)
    return np.std([g[rng.integers(0,n,n)].sum()/den for _ in range(B)])*100
res={}
for r,x in X.items():
    ck=np.array([c is not None for c in x.click]); u=pd.factorize(x.user_id)[0]; h=x.user_id.map(half).fillna(0).values
    w=x.seg.isin(['fav','tie','1click']).values
    print(f'\n== round {r}: seg share', x.seg.value_counts(normalize=True).round(3).to_dict())
    print('n_slate dist', x.n_slate.value_counts(normalize=True).sort_index().round(3).to_dict(), 'mean', x.n_slate.mean().round(2))
    print('n_slate==1 by seg', x.groupby('seg').apply(lambda g:(g.n_slate==1).mean()).round(3).to_dict(), '| mean n_slate by seg', x.groupby('seg').n_slate.mean().round(2).to_dict())
    won=lambda k: np.array([p is not None and p==c for p,c in zip(x[k],x.click)],float)
    ons=lambda k: np.array([p is not None and p in s for p,s in zip(x[k],x.slate)],float)
    base=won('p_count'); den=(ck&w).sum()
    print('ours realised', won('ours')[ck].mean().round(4), 'warm:',won('ours')[ck&w].mean().round(4),'| count rule warm', base[ck&w].mean().round(4))
    rows=[]
    for k in ['recent']+GRID:
        a=won('p_'+str(k)); d=np.where(ck&w,a-base,0)
        rows.append(dict(rule=str(k),real=a[ck&w].mean()*100,d=d.sum()/den*100,se=boot(d,u,den),h0=d[h==0].sum()/(ck&w&(h==0)).sum()*100,h1=d[h==1].sum()/(ck&w&(h==1)).sum()*100,onslate=ons('p_'+str(k))[w].mean()))
    t=pd.DataFrame(rows).set_index('rule'); res[r]=t; print(t.round(2).to_string())
    # rival presence: P(rule pick on slate | our offer != rule pick), warm rows
    for k in ['count','recent',(0.1,0.1)]:
        p=x['p_'+str(k)].values; m=w&(x.ours.values!=p)
        print(f'  rival offers {k} pick (rows where ours != it): {ons("p_"+str(k))[m].mean():.3f} of {m.sum()} rows; ours==pick share {np.mean(x.ours.values[w]==p[w]):.3f}')
    # slates where our pick is the only one / n_slate==2
    print('  ours on slate', ons('ours').mean())
g=res[1].join(res[2],lsuffix='_r1',rsuffix='_r2').iloc[1:]
print('\nGrid: corr of d (r1 vs r2)', np.corrcoef(g.d_r1,g.d_r2)[0,1].round(3), 'spearman', g.d_r1.rank().corr(g.d_r2.rank()).round(3))
b1=g.d_r1.idxmax(); b2=g.d_r2.idxmax()
print('r1-selected',b1,'r1 d',g.d_r1[b1].round(2),'-> r2 d',g.d_r2[b1].round(2),'| r2-best',b2,g.d_r2[b2].round(2),'| r2-selected in r1',g.d_r1[b2].round(2))
