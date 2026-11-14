# follow-up: tie-break variants, spacing (distinct days), fit-on-half0 / confirm-on-half1 for ACT-R d, Hawkes tau, geometric r
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
rng=np.random.default_rng(11)
def pick(C,s):
    o=np.lexsort((-s,C.rowid.values)); x=C.iloc[o]; return x[~x.rowid.duplicated()].set_index('rowid')
def boot(d,users,B=400):
    g=pd.DataFrame({'u':users,'d':d}).groupby('u').d.agg(['sum','size']).values
    return np.std([(lambda s:s[0]/s[1])(g[rng.integers(0,len(g),len(g))].sum(0)) for _ in range(B)])*100
D={Td:pd.read_pickle(f'flat_T{Td}.pkl') for Td in [2.0,3.0,4.0]}
def fam(C,K):
    ci=K[:,0].astype(int); age=K[:,1]; rk=K[:,2]; n=len(C); bc=lambda w: np.bincount(ci,weights=w,minlength=n)
    la=(C.ts-C.last_clk).values/86400.; cnt=C.nclk.values.astype(float)
    first=np.full(n,-1.); np.maximum.at(first,ci,age)
    # distinct click-days per candidate (spacing)
    dd=pd.DataFrame({'c':ci,'d':np.floor(K[:,3]).astype(int)}).drop_duplicates().groupby('c').size().reindex(range(n)).fillna(0).values
    F={'shipped':cnt-la/1000,'tie_oldest_first':cnt+first/1000,'tie_meanrecency':cnt-bc(age)/np.maximum(cnt,1)/1000,'tie_sumgeom':cnt+bc(0.95**rk)/1000,
       'days_then_cnt':dd*100+cnt-la/1000,'cnt_then_days':cnt+dd/100-la/1e5,'cnt+0.5days':cnt+0.5*dd-la/1000,'cnt+1days':cnt+dd-la/1000,'cnt+2days':cnt+2*dd-la/1000,
       'log-odds(actr full) ln(sum age^-.3)':np.log(bc((age+1)**-0.3)+1e-9)}
    for d in [0.05,0.1,0.2,0.3,0.4,0.5,0.75]: F[('actr',d)]=bc((age+0.02)**-d)
    for t in [2,3,4,6,8,12,16,32,64]: F[('hawkes',t)]=bc(np.exp(-age/t))
    for r in [0.99,0.98,0.95,0.9,0.85,0.8]: F[('geom',r)]=bc(r**rk)
    return F
res={}
for Td,(C,K) in D.items():
    F=fam(C,K); b=pick(C,F['shipped'])
    for k,v in F.items():
        x=pick(C,v).loc[b.index]; res[(Td,k)]=pd.DataFrame({'user':x.user.values,'half':x.half.values,'d':x.won.values.astype(float)-b.won.values,'on':x.on_slate.values,'won':x.won.values,'bon':b.on_slate.values,'bwon':b.won.values})
print('--- non-parametric variants: dLB (se) per T, on-slate share, on-slate score')
for k in ['shipped','tie_oldest_first','tie_meanrecency','tie_sumgeom','days_then_cnt','cnt_then_days','cnt+0.5days','cnt+1days','cnt+2days','log-odds(actr full) ln(sum age^-.3)']:
    print(f'{k:38s}',' | '.join(f"T{Td:.0f}: dLB {res[(Td,k)].d.mean()*100:+.2f} ({boot(res[(Td,k)].d.values,res[(Td,k)].user.values):.2f}) on {res[(Td,k)].on.mean()*100:.1f} os {res[(Td,k)].won.sum()/res[(Td,k)].on.sum()*100:.1f} LB {res[(Td,k)].won.mean()*100:.2f}" for Td in D))
print('--- parametric: select on half0 pooled over T=2,3 ; confirm on half1 at each T (and half1 T=4 = cleanest)')
for f in ['actr','hawkes','geom']:
    ps=[k[1][1] for k in res if k[0]==2.0 and isinstance(k[1],tuple) and k[1][0]==f]
    sel={p:np.mean([res[(Td,(f,p))].query('half==0').d.mean() for Td in [2.0,3.0]])*100 for p in ps}
    best=max(sel,key=sel.get); print(f,'half0 sel dLB by param',{p:round(v,2) for p,v in sel.items()},'-> best',best)
    for Td in D:
        r=res[(Td,(f,best))]; h=r[r.half==1]
        print(f"   confirm T{Td:.0f} half1: dLB {h.d.mean()*100:+.2f} (se {boot(h.d.values,h.user.values):.2f}); all users: dLB {r.d.mean()*100:+.2f} (se {boot(r.d.values,r.user.values):.2f}) on-slate {r.on.mean()*100:.2f} vs {r.bon.mean()*100:.2f}, os_score {r.won.sum()/r.on.sum()*100:.2f} vs {r.bwon.sum()/r.bon.sum()*100:.2f}, LB {r.won.mean()*100:.2f} vs {r.bwon.mean()*100:.2f}")
