from lib import *
import lightgbm as lgb, warnings; warnings.filterwarnings("ignore")
hr=ev.hr.values; ALL=np.ones(len(ev),bool); c=cand; E=hr<36
c["c_log"]=c.c-c.c_game; c["M"]=c.s-c.c; c["sc"]=md(.1,.1)
c["rk"]=c.groupby("rowid").sc.rank(ascending=False,method="first"); c["ncand"]=c.groupby("rowid").itemID.transform("size")
c["on"]=np.array([(e,i) in slate for e,i in zip(c.event_id,c.itemID)]); c["y"]=(c.itemID==c.ci).astype(int)
n=lab.groupby("event_id").size(); c["nother"]=c.event_id.map(n).values-c.on.astype(int)
F=["c","c_game","c_log","s","s_ck","since","since_ck","age","hr","ncand","rk","nother","k"]
c["qhat"]=np.nan
for h in (0,1):
    tr=c[(c.half!=h)&c.on&(c.clicked==1)]; m=lgb.train(dict(objective="binary",learning_rate=0.03,num_leaves=31,min_data_in_leaf=100,verbose=-1),lgb.Dataset(tr[F].astype(float),tr.y),300)
    te=c.half==h; c.loc[te,"qhat"]=m.predict(c.loc[te,F].astype(float))
t=c[c.on&(c.clicked==1)]; print("calibration on-slate (out-of-fold): mean q %.3f mean y %.3f"%(t.qhat.mean(),t.y.mean()))
print(t.assign(b=pd.qcut(t.qhat,8)).groupby("b",observed=True).agg(q=("qhat","mean"),y=("y","mean")).round(3).T.to_string())
print("off-slate candidates on clicked rows: n %d mean qhat %.3f ; rank-1 off-slate n %d qhat %.3f"%((~c.on&(c.clicked==1)).sum(),c[~c.on&(c.clicked==1)].qhat.mean(),((~c.on)&(c.clicked==1)&(c.rk==1)).sum(),c[(~c.on)&(c.clicked==1)&(c.rk==1)].qhat.mean()))
Q=c.set_index(["rowid","itemID"]).qhat.to_dict(); ON=c.set_index(["rowid","itemID"]).on.to_dict()
rid=ev.rowid.values; u=ev.user_id.values; half=ev.half.values; N=ck.sum(); day=(hr//24).astype(int)
def val(new):
    """realised (off-slate=0) and corrected (off-slate -> qhat) per-row value on clicked rows"""
    real=((new==ci)&ck).astype(float); cor=real.copy()
    for i in np.where(ck)[0]:
        key=(rid[i],new[i])
        if key in ON and not ON[key]: cor[i]=Q[key]
    return real,cor
r0,c0=val(r3)
def rep(name,new):
    r,co=val(new); out=[]
    for a,b in ((r,r0),(co,c0)):
        d=a-b; gs=pd.Series(d).groupby(u).sum().values; se=np.sqrt(len(gs))*gs.std()/N*100
        out.append(f"{d[ck].mean()*100:+.2f} ({se:.2f}) h {d[ck&(half==0)].mean()*100:+.2f}/{d[ck&(half==1)].mean()*100:+.2f}")
    d=co-c0; dd=' '.join(f"{d[ck&(day==i)].mean()*100:+.2f}" for i in range(5))
    print(f"{name:26s} realised {out[0]} | corrected {out[1]} days {dd}",flush=True)
print("r3 corrected level %.2f (realised %.2f)"%(c0[ck].mean()*100,r0[ck].mean()*100))
def gw(w,m=.1,d=.1,f=None):
    cg=c.c_game if f is None else f(c.c_game); num=c.c_log+w*cg-m*c.M; return np.where(num>0,num/(1+d*c.since),num)
V={"m0 d.1":md(0,.1),"m.05 d.1":md(.05,.1),"m.2 d.1":md(.2,.1),"m.1 d0":md(.1,0),"m.1 d.2":md(.1,.2),"gamew .5":gw(.5),"gamew .75":gw(.75),"gamew 1.5":gw(1.5),
   "sqrt game":gw(1,f=np.sqrt),"gamew.5 m.2":gw(.5,m=.2),"sqrt m.2":gw(1,m=.2,f=np.sqrt),"qhat argmax":c.qhat.values}
for nm,s in V.items():
    p=pick(s); rep(nm+" all",mix(p,ALL)); rep(nm+" <36h",mix(p,E))
