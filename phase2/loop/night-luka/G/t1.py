from evallib import *
import sys
NT={1:None,2:33934}
for r in (2,1):
    c,ev=load(r); nt=int(ev.clk.sum()); print("round",r,"clicked total",nt)
    ref=evalp(c,ev,base(c),name="base")
    if r==2:
        p=pd.read_csv("C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/day0/p_early36_altA.csv").set_index("rowid").itemID
        print("agree with file:",(ref.itemID==p.reindex(ref.index)).mean(), "file hit",(p.reindex(ref.index)==ref.ci).mean())
    T={"c only":c.c,"m.2 all":base(c,.2,.2),"m.1 all":base(c,.1,.1),"cn (slate-weighted clicks)":(c.cn-np.where(c.hrs<36,.2,.1)*c.miss)/(1+.1*c.ssl),
       "missw":(c.c-np.where(c.hrs<36,.6,.3)*c.missw)/(1+.1*c.ssl),
       "solo clicks .5":(c.c-0.5*c.c_solo-np.where(c.hrs<36,.2,.1)*c.miss)/(1+.1*c.ssl),
       "new clicks x1.5":(c.c+0.5*c.c_new-np.where(c.hrs<36,.2,.1)*c.miss)/(1+.1*c.ssl),
       "old clicks x1.5":(c.c+0.5*c.c_old-np.where(c.hrs<36,.2,.1)*c.miss)/(1+.1*c.ssl),
       "ratio c/(s+1)":c.c/(c.s+1),"c^2/s":c.c**2/c.s,
       }
    for k,v in T.items(): evalp(c,ev,v,ref,k,nt)
