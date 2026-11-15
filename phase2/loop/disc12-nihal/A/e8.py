import pandas as pd,numpy as np
f=pd.read_parquet('feat.parquet'); t0=f.timestamp.min(); f['day']=((f.timestamp-t0)//86400).astype(int); ni=f.i.max()+1
rng=np.random.default_rng(0)
for TD in (2,1):
    tr=f[f.day<TD]; base=tr.groupby('uidx').clicked.mean()
    ia=tr.assign(exp=tr.uidx.map(base)).groupby('i').agg(c=('clicked','sum'),e=('exp','sum'))
    lift=((ia.c+50*ia.c.sum()/ia.e.sum())/(ia.e+50)); rc=ia.c.rank(ascending=False,method='first'); rl=lift.rank(ascending=False,method='first')
    te=f[(f.day==TD)&(f.pcn==0)]
    for K in (1,5,20,100):
        A=te[te.i.map(rc)<=K].groupby('u').clicked.agg(['sum','size']); B=te[te.i.map(rl)<=K].groupby('u').clicked.agg(['sum','size'])
        us=sorted(set(A.index)|set(B.index)); a=A.reindex(us).fillna(0).to_numpy(); b=B.reindex(us).fillna(0).to_numpy(); idx=rng.integers(0,len(us),(300,len(us)))
        d=b[idx].sum(1)[:,0]/b[idx].sum(1)[:,1]-a[idx].sum(1)[:,0]/a[idx].sum(1)[:,1]
        print(f'test day {TD} top{K}: by clicks {100*a[:,0].sum()/a[:,1].sum():.3f}% (n {int(a[:,1].sum())})  by lift {100*b[:,0].sum()/b[:,1].sum():.3f}%  diff {100*(b[:,0].sum()/b[:,1].sum()-a[:,0].sum()/a[:,1].sum()):+.3f} (SE {100*d.std():.3f}) overlap {len(set(rc[rc<=K].index)&set(rl[rl<=K].index))}/{K}')
