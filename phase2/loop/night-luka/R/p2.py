from lib import *
hr=ev.hr.values; ALL=np.ones(len(ev),bool); E=hr<36
c=cand
print("cand rows",len(c),"per row",len(c)/c.rowid.nunique()); print(c[["c","c_game","s","s_ck","since","since_ck","age"]].describe().loc[["mean","50%","max"]].round(2).to_string())
print("--- miss split (competitive = displays in events with a click on another item)")
mc=c.s_ck-c.c; mn=c.s-c.s_ck
for wc,wn in [(.1,0),(0,.1),(.2,0),(0,.2),(.2,.05),(.05,.2),(.3,0),(0,.3)]:
    num=c.c-wc*mc-wn*mn; 
    for dn,since in (("sinceAll",c.since),("sinceCk",c.since_ck),("sinceNo",c.since-c.since_ck)):
        sc=np.where(num>0,num/(1+.1*since),num); score(f"mc{wc} mn{wn} {dn}",mix(pick(sc),ALL))
print("--- last-click / age")
score("lastclick all",mix(pick(-c.age),ALL)); score("lastclick <36h",mix(pick(-c.age),E)); score("lastclick <12h",mix(pick(-c.age),hr<12))
for b in (.02,.05,.1,.2):
    sc=md(.1,.1)/(1+b*c.age)*np.where(md(.1,.1)>0,1,0)+np.where(md(.1,.1)>0,0,md(.1,.1)); score(f"agedecay {b} all",mix(pick(sc),ALL)); score(f"agedecay {b} <36h",mix(pick(sc),E))
print("--- game-period click weight")
for w in (0.5,1.5,2,3):
    ce=(c.c-c.c_game)+w*c.c_game; num=ce-.1*(c.s-c.c); sc=np.where(num>0,num/(1+.1*c.since),num); score(f"gamew {w} all",mix(pick(sc),ALL)); score(f"gamew {w} <36h",mix(pick(sc),E))
