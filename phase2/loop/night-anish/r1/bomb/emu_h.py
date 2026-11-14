# Emulation probes (history < T, test = clicked round-1 rows >= T), paired dLB vs round-3 policy (rows_T*.pkl r3 column).
import collections, numpy as np, pandas as pd, sys
H='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness/'
R0=1736380800; DAY=86400
ev=pd.read_pickle(H+'ev.pkl')
cat=pd.read_parquet('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r1in/catalog.parquet',columns=['itemID','valid_from','valid_to'])
cv=dict(zip(cat.itemID,zip(cat.valid_from,cat.valid_to)))
valid=lambda it,ts:(lambda v:v is not None and v[0]<=ts<v[1])(cv.get(it))
def boot(U,x,B=300,seed=0):
    g=pd.DataFrame(dict(u=U,x=x)).groupby('u').x.agg(['sum','size']).values; rng=np.random.default_rng(seed)
    return np.std([(lambda s:s[0]/s[1])(g[rng.integers(0,len(g),len(g))].sum(0)) for _ in range(B)])*100
for Td in [3.0,4.0]:
    T=R0+int(Td*DAY); R=pd.read_pickle(H+f'rows_T{Td}.pkl'); R=R[R.r3.notna()].reset_index(drop=True)
    st={}
    for u in R.u.unique():
        cnt=collections.Counter(); last={}; dec={}; pool=collections.Counter(); npool=0; k=0
        for (ts,sl,c,r1,rid,o) in ev[u]:
            if ts>=T: break
            if r1:
                npool+=1; pool.update(set(sl)-{o})
            if c: cnt[c]+=1; last[c]=ts
        st[u]=(cnt,last,pool,npool)
    rng=np.random.default_rng(7)
    pol={'H1_rec_if_both_cov':[], 'H1_ctrl_rand':[], 'H2_crowd_rec':[], 'H2_ctrl_rand':[]}; seg=[]
    for r in R.itertuples():
        cnt,last,pool,npool=st[r.u]; vv=[i for i in cnt if valid(i,r.ts)]
        fp=lambda i: pool[i]/npool if npool else 0.0
        rec=max(vv,key=lambda i:last[i]); base=r.r3
        cond1 = rec!=base and fp(rec)>=0.5 and fp(base)>=0.5
        # H2: predicted slate crowded with past clicks (>=2 other valid past clicks with f_pool>=0.5): offer most recent
        kother=sum(1 for i in vv if i!=base and fp(i)>=0.5)
        cond2 = rec!=base and kother>=2
        pol['H1_rec_if_both_cov'].append(rec if cond1 else base)
        pol['H1_ctrl_rand'].append((rec if rng.random()<0.5 else base) if cond1 else base)
        pol['H2_crowd_rec'].append(rec if cond2 else base)
        alt=[i for i in vv if i!=base]
        pol['H2_ctrl_rand'].append(alt[rng.integers(len(alt))] if cond2 else base)
        seg.append((cond1,cond2))
    U=R.u.values; w0=(R.r3==R.click).values.astype(float)
    print(f'T={Td} rows {len(R)} r3 LB {w0.mean()*100:.2f}; cond1 rows {np.mean([s[0] for s in seg])*100:.1f}% cond2 rows {np.mean([s[1] for s in seg])*100:.1f}%')
    for k,v in pol.items():
        v=np.array(v,dtype=object); w=(v==R.click.values).astype(float); on=np.array([i in s for i,s in zip(v,R.slate)])
        d=v!=R.r3.values
        print(f'  {k:20s} onslate {on.mean()*100:.2f} LB {w.mean()*100:.2f} dLB {(w-w0).mean()*100:+.2f} (SE {boot(U,w-w0):.2f}) differ {d.mean()*100:.1f}%  in-seg win new {w[d].mean()*100:.1f} vs r3 {w0[d].mean()*100:.1f}')
