from evallib import *
for d in (0,1,2,2.5,3):
    c=pd.read_parquet(f"ps_{d}.parquet"); ev=pd.read_parquet(f"psev_{d}.parquet"); nt=int(ev.clk.sum())
    c["umax"]=c.groupby("rowid").c.transform("max"); c["uc"]=c.groupby("rowid").c.transform("sum")
    print("== cut day",d,"clicked",nt)
    ref=evalp(c,ev,base(c),name="base",verbose=False)
    alt=pick(c,base(c,.1,.1)); alt=alt[alt.clk==1].set_index("rowid")
    dd=(alt.y-ref.y.reindex(alt.index)); e=alt.hrs<36
    g=pd.DataFrame({"d":dd[e],"b":pd.cut(alt.umax[e],[0,1,2,3,5,100])}).groupby("b",observed=True).d.agg(["sum","size"])
    print(" m.1flat - base, early rows, by user's max c:", {str(k):(int(v["sum"]),int(v["size"])) for k,v in g.iterrows()})
    early=c.hrs<36
    T={"U1 item c==1:.2 else .05":(c.c-np.where(c.c==1,.2,.05)*c.miss)/(1+.1*c.ssl),
       "U2 m=.2/c":(c.c-.2/c.c*c.miss)/(1+.1*c.ssl),
       "U2b m=.3/c":(c.c-.3/c.c*c.miss)/(1+.1*c.ssl),
       "U2c early .3/c late .1":(c.c-np.where(early,.3/c.c,.1)*c.miss)/(1+.1*c.ssl),
       "U3 umax<=2:.2 else .05 (early), .1 late":(c.c-np.where(early,np.where(c.umax<=2,.2,.05),.1)*c.miss)/(1+.1*c.ssl),
       "U3b umax<=3:.2 else .05 (early), .1 late":(c.c-np.where(early,np.where(c.umax<=3,.2,.05),.1)*c.miss)/(1+.1*c.ssl),
       "U4 early m=.4/(1+umax)":(c.c-np.where(early,.5/(1+c.umax),.1)*c.miss)/(1+.1*c.ssl),
       "U5 early m=.2 on min(miss,..)": (c.c-np.where(early,.2,.1)*c.miss*np.minimum(1,2/c.umax))/(1+.1*c.ssl),
       }
    for k,v in T.items(): evalp(c,ev,v,ref,k,nt)
