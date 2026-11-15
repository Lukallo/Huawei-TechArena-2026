# oracle-state: sequential replay of r2 with true in-round state; formula pick among valid past clicks (incl in-round)
import pandas as pd, numpy as np
B="C:/Users/luka/Documents/Huawei/"
lab=pd.read_csv(B+"phase-2-round-2-labels.csv"); cat=pd.read_csv(B+"phase-2-round-2-input/catalog.csv").set_index("itemID")
vt=cat.valid_to.to_dict(); vf=cat.valid_from.to_dict()
x=pd.read_csv(B+"phase-2-round-2-input/x_pred.csv"); t0=x.timestamp.min()
lab=lab.sort_values(["user_id","timestamp"],kind="stable")
rows=[]
for u,g in lab.groupby("user_id",sort=False):
    st={}  # item -> [c,miss,ssl]
    k=0
    for (eid,t),e in g.groupby(["event_id","timestamp"],sort=False):
        items=e.itemID.tolist(); cl=e.clicked.tolist()
        ci=items[cl.index(1)] if 1 in cl else None
        if t>=t0:
            best={}
            for m in (0.1,0.2,0.3):
              for d in (0.1,):
                b=None;bs=-1e9
                for i,(c,ms,ssl,sr) in st.items():
                    if c>0 and vt.get(i,0)>t and vf.get(i,1e18)<=t:
                        s=(c-m*ms)/(1+d*ssl)
                        if s>bs: bs=s;b=i
                best[m]=b
            rows.append((u,t,k,len(items),ci,best[0.1],best[0.2],best[0.3],best[0.2] in items if best[0.2] else False)); k+=1
        for i,c in zip(items,cl):
            s=st.setdefault(i,[0,0,0,0])
            if c: s[0]+=1; s[2]=0
            else: s[1]+=1; s[2]+=1
df=pd.DataFrame(rows,columns=["user_id","t","k","n","ci","b1","b2","b3","on"])
df.to_parquet("oracle2.parquet")
c=df[df.ci.notna()&df.b2.notna()]
for b in ("b1","b2","b3"): print(b,"oracle-state hit",(c[b]==c.ci).mean(),"n",len(c))
print("onslate",c.on.mean())
print(c.assign(h=c.b2==c.ci).groupby("k").h.mean().round(3).to_dict())
print(c.assign(h=c.b2==c.ci).groupby("n").h.agg(["mean","size"]).round(3))
