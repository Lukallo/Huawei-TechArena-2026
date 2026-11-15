from evallib import *
import pseudo
from pseudo import lab,T0,build
import itertools
for d in (1,2,2.5,3):
    cut=T0+int(d*86400)
    c=pd.read_parquet(f"ps_{d}.parquet"); ev=pd.read_parquet(f"psev_{d}.parquet"); nt=int(ev.clk.sum())
    h=lab[lab.timestamp<cut]
    age=(cut-h.timestamp)/86400
    ne=h.groupby("user_id").ei.transform("max"); eage=ne-h.ei
    extra={}
    for hl in (2,4,8):
        extra[f"cT{hl}"]=h.clicked*0.5**(age/hl); extra[f"mT{hl}"]=(1-h.clicked)*0.5**(age/hl)
    for hl in (8,15,30):
        extra[f"cE{hl}"]=h.clicked*0.5**(eage/hl); extra[f"mE{hl}"]=(1-h.clicked)*0.5**(eage/hl)
    X=pd.DataFrame(extra).assign(user_id=h.user_id.values,itemID=h.itemID.values).groupby(["user_id","itemID"]).sum().reset_index()
    c=c.merge(X,on=["user_id","itemID"],how="left")
    c["m1"]=c.s1-c.c1; c["m2"]=c.sr-c.cr
    print("== cut day",d,"clicked",nt)
    ref=evalp(c,ev,base(c),name="base (.2<36h/.1, d.1)")
    T={"m.1 flat":base(c,.1,.1),"m.05 flat":base(c,.05,.05),"m.05 flat d.2":base(c,.05,.05,d=.2),"m0 d.2":base(c,0,0,d=.2),
       "m1=.05,m2=0":(c.c-.05*c.m1)/(1+.1*c.ssl),"m1=.1,m2=0":(c.c-.1*c.m1)/(1+.1*c.ssl),"m1=.1,m2=.05":(c.c-.1*c.m1-.05*c.m2)/(1+.1*c.ssl)}
    for hl in (2,4,8): T[f"cT{hl} -.05miss"]=(c[f"cT{hl}"]-.05*c.miss)/(1+.1*c.ssl); T[f"c -.2*mT{hl}"]=(c.c-.2*c[f"mT{hl}"])/(1+.1*c.ssl)
    for hl in (8,15,30): T[f"cE{hl} -.05miss"]=(c[f"cE{hl}"]-.05*c.miss)/(1+.1*c.ssl); T[f"c -.2*mE{hl}"]=(c.c-.2*c[f"mE{hl}"])/(1+.1*c.ssl)
    T["c+.5cr -.05miss"]=(c.c+.5*c.cr-.05*c.miss)/(1+.1*c.ssl)
    for k,v in T.items(): evalp(c,ev,v,ref,k,nt)
