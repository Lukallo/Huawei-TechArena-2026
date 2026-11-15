import pandas as pd, numpy as np
ev = pd.read_pickle("ev2.pkl")
ev["p_on"]=[a in s for a,s in zip(ev.p151, ev.slate)]
ev["same"]=ev.p151==ev.ad
print(ev.groupby(["n","clicked"]).agg(rows=("p_on","size"), p_on=("p_on","mean"), same=("same","mean")).head(8))
print(ev.groupby(["seg","clicked"]).agg(rows=("p_on","size"), p_on=("p_on","mean"), same=("same","mean")))
# user-level: click rate distribution vs hit
c=ev[ev.clicked==1]
u = ev.groupby("user_id").agg(cr=("clicked","mean"), seg=("seg","first"))
uh = c.assign(h=(c.p151==c.ci), a=(c.ad==c.ci)).groupby("user_id").agg(h=("h","mean"), a=("a","mean"), nc=("h","size"))
u = u.join(uh)
u["crb"]=pd.cut(u.cr,[-.01,.1,.2,.3,.4,.5,.6,.8,1])
print(u.groupby("crb").agg(users=("cr","size"), h=("h","mean"), a=("a","mean")))
