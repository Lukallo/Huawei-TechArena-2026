from evallib import *
import pseudo
from pseudo import lab,T0
tot={}
for d in (0.5,1,1.5,2,2.5,3):
    cut=T0+int(d*86400)
    c,ev=pseudo.build(cut,T0+432000); nt=int(ev.clk.sum())
    nr2=lab[(lab.timestamp>=T0)&(lab.timestamp<cut)].groupby("user_id").event_id.nunique()
    c["nr"]=c.user_id.map(nr2).fillna(0); c["m1"]=c.s1-c.c1; c["m2"]=c.sr-c.cr
    h=lab[lab.timestamp<cut]; age=(cut-h.timestamp)/86400
    X=pd.DataFrame({"cT8":h.clicked*0.5**(age/8),"user_id":h.user_id.values,"itemID":h.itemID.values}).groupby(["user_id","itemID"]).sum().reset_index()
    c=c.merge(X,on=["user_id","itemID"],how="left")
    early=c.hrs<36; deep=c.nr>=3
    print("== cut day",d,"clicked",nt,"deep-user share of rows",round(deep.mean(),2))
    ref=evalp(c,ev,base(c),name="base",verbose=False)
    mH1=np.where(early&~deep,.2,.1)
    T={"H1 early .2 only if <3 recent-round events":(c.c-mH1*c.miss)/(1+.1*c.ssl),
       "H1b deep: m=.05":(c.c-np.where(deep,.05,np.where(early,.2,.1))*c.miss)/(1+.1*c.ssl),
       "H1c deep: m_old=.1 m_recent=0":(c.c-np.where(deep,.1*c.m1/np.maximum(c.miss,1e-9),np.where(early,.2,.1))*c.miss)/(1+.1*c.ssl),
       "H1+H2 c+.5*c_recent":(c.c+.5*c.cr-mH1*c.miss)/(1+.1*c.ssl),
       "H1+H2b cT8*1.5":(1.5*c.cT8-mH1*c.miss)/(1+.1*c.ssl),
       }
    out={}
    for k,v in T.items(): out[k]=evalp(c,ev,v,ref,k,nt)
    # incremental H2 over H1
    print(" incremental over H1:"); r1=out["H1 early .2 only if <3 recent-round events"]
    for k in ("H1b deep: m=.05","H1c deep: m_old=.1 m_recent=0","H1+H2 c+.5*c_recent","H1+H2b cT8*1.5"): evalp(c,ev,T[k],r1,"  "+k,nt)
