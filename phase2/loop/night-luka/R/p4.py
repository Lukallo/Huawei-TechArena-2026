from lib import *
hr=ev.hr.values; ALL=np.ones(len(ev),bool); c=cand; E=hr<36
hyb=mix(pick(md(.2,.1)),E)
# lock-in in round-1 game history vs round 2 labels
g=fbj[(fbj.clicked==1)&(fbj.ts>=T0-5*86400)].sort_values(["user_id","ts"]); g["rep"]=g.duplicated(["user_id","itemID"]); print("round-1 game: clicked events",len(g),"repeat-of-earlier-in-round share",g.rep.mean().round(3))
l=fbj[(fbj.clicked==1)&(fbj.ts<T0-5*86400)].sort_values(["user_id","ts"]); print("pre-game log: clicked",len(l),"repeat share",l.duplicated(["user_id","itemID"]).mean().round(3))
k=ev[ev.clicked==1].sort_values(["user_id","timestamp"]); print("round 2: repeat share",k.duplicated(["user_id","ci"]).mean().round(3), "known only",k[k.known].duplicated(["user_id","ci"]).mean().round(3))
# first clicked row of known users in round 2: which history item?
f=k[k.known].drop_duplicates("user_id")
top=lambda col: c.sort_values(["rowid",col,"lastc"],ascending=[True,False,False]).drop_duplicates("rowid").set_index("rowid").itemID
c["c_log"]=c.c-c.c_game; c["negage"]=-c.age
for nm,s in (("r3 pick",ev.drop_duplicates("rowid").set_index("rowid").r3),("last click",top("negage")),("top c_game",top("c_game")),("top c_log",top("c_log")),("top c",top("c"))):
    a=f.rowid.map(s); allr=k[k.known]; b=allr.rowid.map(s)
    print(f"{nm:12s} first in-round click hit {100*(a==f.ci).mean():.1f}  all clicked rows {100*(b==allr.ci).mean():.1f}")
# is the first in-round click an item clicked in round-1 game / log / never?
cs=c.groupby(["rowid","itemID"]).agg(cg=("c_game","first"),cl=("c_log","first")).reset_index()
ff=f.merge(cs,left_on=["rowid","ci"],right_on=["rowid","itemID"],how="left")
print("first click source: game-clicked %.1f, log-only %.1f, not a valid past click %.1f"%(100*(ff.cg>0).mean(),100*((ff.cg==0)&(ff.cl>0)).mean(),100*ff.cg.isna().mean()))
aa=k[k.known].merge(cs,left_on=["rowid","ci"],right_on=["rowid","itemID"],how="left"); aa["day"]=(aa.hr//24).astype(int)
print(aa.groupby("day").apply(lambda d: pd.Series({"game":(d.cg>0).mean(),"logonly":((d.cg==0)&(d.cl>0)).mean(),"notpast":d.cg.isna().mean()})).round(3).to_string())
# calibration: P(clicked | candidate on slate, event clicked) by c_game and c_log
c["on"]=[(e,i) in slate for e,i in zip(c.event_id,c.itemID)]; c["y"]=(c.itemID==c.ci)
t=c[(c.clicked==1)&c.on]; t=t.assign(cgb=t.c_game.clip(0,5),clb=t.c_log.clip(0,4),day0=t.hr<24)
print("P(click|on slate) by c_game x c_log (all days)"); print(t.pivot_table(index="cgb",columns="clb",values="y",aggfunc="mean").round(2).to_string())
print("n"); print(t.pivot_table(index="cgb",columns="clb",values="y",aggfunc="size").to_string())
print("day0 only"); print(t[t.day0].pivot_table(index="cgb",columns="clb",values="y",aggfunc="mean").round(2).to_string())
print("on-slate share of candidates by c_game"); print(c[c.clicked==1].assign(cgb=c.c_game.clip(0,5)).groupby("cgb").on.mean().round(2).to_dict())
print("--- concave game count")
M=(c.s-c.c)
for nm,f_ in (("cap1",lambda g:g.clip(0,1)),("cap2",lambda g:g.clip(0,2)),("cap3",lambda g:g.clip(0,3)),("sqrt",np.sqrt),("x1.5cap3",lambda g:1.5*g.clip(0,3))):
    num=c.c_log+f_(c.c_game)-.1*M; s=np.where(num>0,num/(1+.1*c.since),num); score(f"{nm} all",mix(pick(s),ALL)); score(f"{nm} <36h",mix(pick(s),E))
