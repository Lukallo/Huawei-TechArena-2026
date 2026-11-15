import pandas as pd, numpy as np, zlib
lab=pd.read_parquet("lab.parquet"); m=pd.read_parquet("m2.parquet")
T0=1736812800
A="itm_80aaf0d0c7b07f6e4f37baa26c3e94ad"; B="itm_ec1704e050af0e1a5138d716efb34042"
pre=lab[lab.timestamp<T0]
st=pre.groupby(["user_id","itemID"]).clicked.agg(bs="size",bc="sum").reset_index()
seenA=set(pre[pre.itemID==A].user_id); seenB=set(pre[pre.itemID==B].user_id)
m=m.merge(st,left_on=["u","b"],right_on=["user_id","itemID"],how="left")
m["wr"]=m.bc/m.bs; m["warm"]=m.bc>0
m["alt"]=np.where(~m.u.isin(seenA),A,np.where(~m.u.isin(seenB),B,None))
m["half"]=[zlib.crc32(u.encode())%2 for u in m.u]
rng=np.random.default_rng(1)
def ev(mask,name):
    p=np.where(mask&m.alt.notna(),m.alt,m.b); sw=(p!=m.b)
    c=m.c==1; d=((p==m.ci).astype(float)-(m.b==m.ci).astype(float))
    out=[]
    for hsel,hn in [(m.half>=0,"all"),(m.half==0,"h0"),(m.half==1,"h1")]:
        cc=c&hsel; g=pd.DataFrame({"u":m.u[cc],"d":d[cc]}).groupby("u").d.sum().to_numpy(); n=cc.sum()
        bs=g[rng.integers(0,len(g),(400,len(g)))].sum(1)/n*100
        out.append(f"{hn} {d[cc].sum()/n*100:+.3f} (SE {bs.std():.3f})")
    on=np.mean([pp in s for pp,s in zip(p[sw&c],S[sw&c])]) if (sw&c).any() else 0
    print(f"{name:34s} swapped rows {sw.sum():5d} clicked {int((sw&c).sum()):4d} alt-on-slate {on:.2f} | "+" | ".join(out))
    return p
S=lab[lab.timestamp>=T0].groupby("event_id").itemID.agg(set).reindex(m.event_id).to_numpy()
for kmax in [0,1,2]:
    for thr in [0.1,0.2,0.34]:
        mask=m.warm&(m.wr<=thr)&(m.k<=kmax); ev(mask,f"wr<={thr} k<={kmax}")
        # control: same number of warm users with wr>thr, random
        us=m[m.warm&(m.wr>thr)&(m.k==0)].u.unique(); nu=m[mask].u.nunique()
        cu=set(rng.choice(us,min(nu,len(us)),replace=False)); ev(m.warm&m.u.isin(cu)&(m.k<=kmax),f"  control random warm k<={kmax}")
p=ev(m.warm&(m.wr<=0.2)&(m.k<=0),"final"); m.assign(itemID=p)[["rowid","itemID"]].to_csv("pred_freshhit_wr02_k0.csv",index=False)
print(m[m.warm].groupby(pd.cut(m[m.warm].wr,[0,.1,.2,.34,.5,1])).u.nunique())
