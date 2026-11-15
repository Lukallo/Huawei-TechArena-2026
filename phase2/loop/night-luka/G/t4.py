from evallib import *
import itertools
for d in (0,1,2,2.5,3):
    c=pd.read_parquet(f"ps_{d}.parquet"); ev=pd.read_parquet(f"psev_{d}.parquet"); nt=int(ev.clk.sum())
    print("== cut day",d,"clicked",nt, "max hrs",c.hrs.max().round(0))
    ref=evalp(c,ev,base(c),name="base")
    # grid constant m,d
    res=[]
    for m,dd in itertools.product((0,0.05,0.1,0.2,0.3,0.5),(0,0.05,0.1,0.2,0.4)):
        p=pick(c,(c.c-m*c.miss)/(1+dd*c.ssl)); p=p[p.clk==1]
        e=p.hrs<36
        res.append((m,dd,p.y.mean()*100,p.y[e].mean()*100,p.y[~e].mean()*100 if (~e).any() else np.nan))
    r=pd.DataFrame(res,columns=["m","d","all","early","late"])
    print("ALL\n",r.pivot(index="m",columns="d",values="all").round(2)); print("EARLY\n",r.pivot(index="m",columns="d",values="early").round(2)); print("LATE\n",r.pivot(index="m",columns="d",values="late").round(2))
