# probes repeat-consumption formulas vs shipped rule (most-clicked, tie most recent) on emulated round 2
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
rng=np.random.default_rng(7)
def rules(C,K):
    ci=K[:,0].astype(int); age=K[:,1]; rk=K[:,2]; n=len(C)
    bc=lambda w: np.bincount(ci,weights=w,minlength=n)
    last_age=(C.ts-C.last_clk).values/86400.
    R={'shipped':C.nclk.values-last_age/1000,'recent':-last_age}
    for d in [0.1,0.2,0.3,0.5,0.75,1.0,1.5]: R[f'actr_d{d}']=bc((age+0.02)**-d)
    for d in [0.1,0.2,0.3,0.5]: R[f'actr_off1_d{d}']=bc((age+1.0)**-d)          # 1-day offset (flatter near 0)
    for tau in [1,2,4,8,16]: R[f'hawkes_tau{tau}']=bc(np.exp(-age/tau))
    for d in [0.1,0.2,0.3,0.5,1.0]: R[f'rankpl_d{d}']=bc((rk+1.0)**-d)          # Anderson-style recency-rank power law
    for r in [0.98,0.95,0.9,0.8,0.6]: R[f'geom_r{r}']=bc(r**rk)                 # TIFU-style geometric decay over click index
    for b in [0.5,1.0,2.0]: R[f'cnt+{b}last']=C.nclk.values+b*(bc((rk==0)*1.0))-last_age/1000  # RepeatNet-ish: bonus for last-clicked
    for b in [0.5,1.0]: R[f'cnt+{b}last3']=C.nclk.values+b*bc((rk<3)*1.0)-last_age/1000
    # ACT-R full: base-level + share-of-history normalisation doesn't change argmax; skip
    return R
def pick(C,s):
    o=np.lexsort((-s,C.rowid.values)); x=C.iloc[o]; return x[~x.rowid.duplicated()].set_index('rowid')
def boot(d,users,B=400):
    g=pd.DataFrame({'u':users,'d':d}).groupby('u').d.agg(['sum','size']).values
    return np.std([(lambda s:s[0]/s[1])(g[rng.integers(0,len(g),len(g))].sum(0)) for _ in range(B)])*100
ALL={}
for Td in [2.0,3.0,4.0]:
    C,K=pd.read_pickle(f'flat_T{Td}.pkl'); R=rules(C,K); P={k:pick(C,v) for k,v in R.items()}; b=P['shipped']; out=[]
    for k,x in P.items():
        x=x.loc[b.index]; d=x.won.values.astype(float)-b.won.values.astype(float)
        both=(x.on_slate&b.on_slate&(x.item!=b.item)).values
        out.append(dict(rule=k,differ=(x.item!=b.item).mean()*100,onslate=x.on_slate.mean()*100,os_score=x.won.sum()/x.on_slate.sum()*100,LB=x.won.mean()*100,dLB=d.mean()*100,se=boot(d,x.user.values) if k!='shipped' else 0,
            dLB_h0=d[x.half.values==0].mean()*100,dLB_h1=d[x.half.values==1].mean()*100,h2h_n=both.sum(),h2h=(x.won.values[both].mean()-b.won.values[both].mean())*100 if both.sum() else 0))
    o=pd.DataFrame(out).round(2); ALL[Td]=o.set_index('rule'); print('T',Td,'rows',len(b)); print(o.to_string())
s=pd.concat({k:v[['dLB','se','dLB_h0','dLB_h1','onslate']] for k,v in ALL.items()},axis=1); print(s.to_string())
