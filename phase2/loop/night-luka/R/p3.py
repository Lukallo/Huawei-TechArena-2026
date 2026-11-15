from lib import *
import itertools
hr=ev.hr.values; ALL=np.ones(len(ev),bool); c=cand
hyb=mix(pick(md(.2,.1)),hr<36); score("HYB X36 (C's pass)",hyb)
# miss events per (user,item): displays without click on that item
ms=fbj[fbj.clicked==0][["user_id","itemID","ts","eclk","j"]].merge(clk[["user_id","itemID","lastc"]],on=["user_id","itemID"])
cm=c[["rowid","user_id","itemID","timestamp"]].reset_index().merge(ms,on=["user_id","itemID"])
cm["dt"]=(cm.timestamp-cm.ts)/86400
def fresh(tau,sel=None):
    w=np.exp(-cm.dt/tau)
    if sel is not None: w=w*sel
    return w.groupby(cm["index"]).sum().reindex(range(len(c)),fill_value=0).values
half=ev.half.values
def sc2(name,new):
    # diff vs r3 and vs hyb with cluster SE, halves
    out=[]
    for ref in (r3,hyb):
        d=(((new==ci)&ck).astype(float)-((ref==ci)&ck)); N=ck.sum(); gs=pd.Series(d).groupby(ev.user_id.values).sum().values
        se=np.sqrt(len(gs))*gs.std()/N*100; out.append((d[ck].mean()*100,se,d[ck&(half==0)].mean()*100,d[ck&(half==1)].mean()*100))
    day=(hr//24).astype(int); d=(((new==ci)&ck).astype(float)-h0); dd=' '.join(f"{d[ck&(day==i)].mean()*100:+.2f}" for i in range(5))
    ch=(new!=r3)&ck; on=np.mean([(e,i) in slate for e,i in zip(ev.event_id.values[ch],new[ch])])
    print(f"{name:30s} vs r3 {out[0][0]:+.2f} ({out[0][1]:.2f}) h {out[0][2]:+.2f}/{out[0][3]:+.2f} | vs HYB {out[1][0]:+.2f} ({out[1][1]:.2f}) h {out[1][2]:+.2f}/{out[1][3]:+.2f} | days {dd} | ch {ch.sum()} on {on:.2f}",flush=True)
    return out
M=(c.s-c.c).values
for tau in (0.5,1,2,4):
    F=fresh(tau); Fn=fresh(tau,(cm.eclk==0)); Fa=fresh(tau,(cm.j>cm.lastc))
    for mf in (0.1,0.2,0.4):
        for nm,FF in (("all",F),("noclk",Fn),("after",Fa)):
            num=c.c-.1*M-mf*FF; s=np.where(num>0,num/(1+.1*c.since),num); sc2(f"tau{tau} mf{mf} {nm}",mix(pick(s),ALL))
