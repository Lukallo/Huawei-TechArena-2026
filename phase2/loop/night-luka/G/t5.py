from evallib import *
import itertools
for d in (0,1,2,3):
    c=pd.read_parquet(f"ps_{d}.parquet"); ev=pd.read_parquet(f"psev_{d}.parquet"); nt=int(ev.clk.sum())
    c["m1"]=c.s1-c.c1; c["m2"]=c.sr-c.cr
    print("== cut day",d,"mean miss r1",c.m1.mean().round(2),"r2",c.m2.mean().round(2),"mean c",c.c.mean().round(2),"cr",c.cr.mean().round(2))
    res=[]
    for a,b in itertools.product((0,0.05,0.1,0.2,0.3),(0,0.05,0.1,0.2,0.3)):
        p=pick(c,(c.c-a*c.m1-b*c.m2)/(1+0.1*c.ssl)); p=p[p.clk==1]; e=p.hrs<36
        res.append((a,b,p.y.mean()*100,p.y[e].mean()*100))
    r=pd.DataFrame(res,columns=["m_r1","m_r2","all","early"])
    print("ALL\n",r.pivot(index="m_r1",columns="m_r2",values="all").round(2)); print("EARLY(<36h)\n",r.pivot(index="m_r1",columns="m_r2",values="early").round(2))
    res=[]
    for m,dd in itertools.product((0,0.05,0.1,0.2,0.3),(0,0.1,0.2)):
        p=pick(c,(c.c-m*c.ssl)/(1+dd*c.ssl)); p=p[p.clk==1]; e=p.hrs<36
        res.append((m,dd,p.y.mean()*100,p.y[e].mean()*100))
    r=pd.DataFrame(res,columns=["m","d","all","early"]); print("ssl-only ALL\n",r.pivot(index="m",columns="d",values="all").round(2))
