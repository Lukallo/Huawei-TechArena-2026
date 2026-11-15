src=open("p5.py").read().split('V={"m0 d.1"')[0]; exec(src)
hyb=mix(pick(md(.2,.1)),E); rh,ch_=val(hyb)
def rep2(name,new):
    r,co=val(new); out=[]
    for a,b in ((r,rh),(co,ch_)):
        d=a-b; gs=pd.Series(d).groupby(u).sum().values; se=np.sqrt(len(gs))*gs.std()/N*100
        out.append(f"{d[ck].mean()*100:+.2f} ({se:.2f}, z {d[ck].mean()*100/se:+.1f}) h {d[ck&(half==0)].mean()*100:+.2f}/{d[ck&(half==1)].mean()*100:+.2f}")
    chg=(new!=hyb)&ck; on=np.mean([ON.get((rid[i],new[i]),True) for i in np.where(chg)[0]])
    print(f"{name:30s} vs HYB realised {out[0]} | corrected {out[1]} | changed-clicked {chg.sum()} onslate {on:.2f}",flush=True)
print("== day-0 variants replacing m.2 d.1 before X h (r3 after), paired vs HYB36")
for nm,s in (("gamew.5",gw(.5)),("gamew.5 m.2",gw(.5,m=.2)),("gamew.7 m.2",gw(.7,m=.2)),("sqrt",gw(1,f=np.sqrt)),("gamew.5 m.15",gw(.5,m=.15))):
    p=pick(s)
    for X in (12,24,36): rep2(f"{nm} <{X}h",np.where(hr<X,mix(p,ALL),hyb))
print("== shuffled control: gamew.5 m.2 <24h applied to users' rows with permuted pick? (random 50% of changed rows reverted)")
p=mix(pick(gw(.5,m=.2)),ALL); new=np.where(hr<24,p,hyb); rng=np.random.default_rng(1); keep=rng.random(len(ev))<.5; rep2("half of changes (dose check)",np.where(keep,new,hyb))
print("== time-decayed misses after 36h on top of HYB")
ms=fbj[fbj.clicked==0][["user_id","itemID","ts"]].merge(clk[["user_id","itemID"]],on=["user_id","itemID"])
cm=c[["rowid","user_id","itemID","timestamp"]].reset_index().merge(ms,on=["user_id","itemID"]); cm["dt"]=(cm.timestamp-cm.ts)/86400
for tau,mf in ((2,.2),(2,.4),(4,.2)):
    Fr=np.exp(-cm.dt/tau).groupby(cm["index"]).sum().reindex(range(len(c)),fill_value=0).values
    num=c.c-.1*c.M-mf*Fr; s=np.where(num>0,num/(1+.1*c.since),num); p=mix(pick(s),ALL); rep2(f"tau{tau} mf{mf} from 36h",np.where(hr>=36,p,hyb)); rep2(f"tau{tau} mf{mf} 36-96h",np.where((hr>=36)&(hr<96),p,hyb))
print("== hour-of-day match bonus (full round, vs HYB)")
ch_h=fbj[fbj.clicked==1][["user_id","itemID","ts"]]; cc=c[["user_id","itemID","timestamp"]].reset_index().merge(ch_h,on=["user_id","itemID"])
dh=np.abs(((cc.timestamp-cc.ts)/3600)%24); dh=np.minimum(dh,24-dh); cc["near"]=(dh<=3).astype(float)
near=cc.groupby("index").near.mean().reindex(range(len(c)),fill_value=0).values
for b in (.1,.3):
    s=md(.1,.1); s2=np.where(s>0,s*(1+b*near),s); rep2(f"hourmatch b{b} from 36h",np.where(hr>=36,mix(pick(s2),ALL),hyb))
