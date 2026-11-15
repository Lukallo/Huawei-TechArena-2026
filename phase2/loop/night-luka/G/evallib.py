import pandas as pd, numpy as np
def load(r):
    c=pd.read_parquet(f"cand{r}.parquet"); ev=pd.read_parquet(f"ev{r}.parquet")
    c["miss"]=c.s-c.c
    return c,ev
def base(c,m1=0.2,m2=0.1,cut=36,d=0.1):
    m=np.where(c.hrs<cut,m1,m2)
    return (c.c-m*c.miss)/(1+d*c.ssl)
def pick(c,score):
    c=c.assign(sc=score)
    c=c.sort_values(["rowid","sc","c","tlc","itemID"],ascending=[True,False,False,False,True],kind="stable")
    return c.drop_duplicates("rowid")
def evalp(c,ev,score,ref=None,name="",ntot=None,verbose=True):
    p=pick(c,score); p=p[p.clk==1]
    hit=p.set_index("rowid").y
    if ref is None:
        if verbose: print(f"{name:30s} hit {hit.mean()*100:.2f} n {len(hit)} onslate {p.onslate.mean():.3f}")
        return p.set_index("rowid")
    d=(hit-ref.y.reindex(hit.index)).values
    ntot=ntot or len(hit)
    pp=p.set_index("rowid"); ch=(pp.itemID!=ref.itemID.reindex(pp.index)).values
    g=pd.Series(d).groupby(pp.user_id.values).sum().values
    rng=np.random.default_rng(0); idx=rng.integers(0,len(g),(300,len(g))); se=g[idx].sum(1).std()/ntot*100
    tot=d.sum()/ntot*100
    hv=pp.half.values; e=pp.hrs.values<48
    f=lambda mk: d[mk].sum()/ntot*100
    print(f"{name:30s} hit {hit.mean()*100:.2f} dTot {tot:+.3f} SE {se:.3f} z {tot/se if se>0 else 0:+.1f} halves {f(hv==0):+.3f}/{f(hv==1):+.3f} d01 {f(e):+.3f} d24 {f(~e):+.3f} changed {ch.mean()*100:.1f}% onslate(changed) {pp.onslate.values[ch].mean() if ch.any() else 1:.3f}")
    return pp
