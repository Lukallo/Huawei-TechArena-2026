import pandas as pd, numpy as np
B="C:/Users/luka/Documents/Huawei/"; I=B+"phase-2-round-2-input/"
cat=pd.read_csv(I+"catalog.csv").set_index("itemID")
ev=pd.read_pickle("rows.pkl"); fbj=pd.read_pickle("fbj.pkl"); lab=pd.read_pickle("lab.pkl")
T0=1736812807
slate=set(zip(lab.event_id,lab.itemID))
g=fbj.groupby(["user_id","itemID"])
clkrows=fbj[fbj.clicked==1]
clk=clkrows.groupby(["user_id","itemID"]).agg(c=("clicked","size"),lastc=("j","max"),lastts=("ts","max"),c_game=("ts",lambda s:(s>=T0-5*86400).sum())).reset_index()
shw=g.agg(s=("j","size"),s_ck=("eclk","sum")).reset_index()   # s_ck = displays in events that had a click
st=clk.merge(shw,on=["user_id","itemID"],how="left")
aft=fbj.merge(clk[["user_id","itemID","lastc"]],on=["user_id","itemID"]); aft=aft[aft.j>aft.lastc]
st=st.merge(aft.groupby(["user_id","itemID"]).agg(since=("j","size"),since_ck=("eclk","sum")).reset_index(),on=["user_id","itemID"],how="left")
st[["since","since_ck"]]=st[["since","since_ck"]].fillna(0)
st=st.merge(fbj.groupby("user_id").J.first().reset_index(),on="user_id"); st["age"]=st.J-st.lastc
st["vf"]=st.itemID.map(cat.valid_from); st["vt"]=st.itemID.map(cat.valid_to)
cand=ev[["rowid","event_id","user_id","timestamp","k","hr","first_hr","clicked","ci","half","r3"]].merge(st,on="user_id")
cand=cand[(cand.vf<=cand.timestamp)&(cand.timestamp<cand.vt)].reset_index(drop=True)
def pick(sc):
    o=cand.assign(sc=sc).sort_values(["rowid","sc","lastc"],ascending=[True,False,False]).drop_duplicates("rowid")
    return ev.rowid.map(o.set_index("rowid").itemID)
def md(m,d,s=None,c=None,since=None):
    s=cand.s if s is None else s; c=cand.c if c is None else c; since=cand.since if since is None else since
    num=c-m*(s-cand.c); return np.where(num>0,num/(1+d*since),num)
base=pick(md(.1,.1)); warm=base.notna().values
r3=ev.r3.astype(object).values; ck=(ev.clicked==1).values; ci=ev.ci.astype(object).values
h0=(r3==ci)&ck
def mix(alt,mask):
    """alt: Series of picks (NaN = keep r3); mask rows where alt applies"""
    a=alt.astype(object).values; use=mask&pd.notna(a); return np.where(use,a,r3)
def score(name,new,verbose=True):
    h=(new==ci)&ck; d=(h.astype(float)-h0)
    N=ck.sum(); u=ev.user_id.values
    gs=pd.Series(d).groupby(u).sum().values; se=np.sqrt(len(gs))*gs.std()/N*100
    hf=ev.half.values; day=(ev.hr.values//24).astype(int)
    parts=[d[ck&(hf==i)].mean()*100 for i in (0,1)]
    dd=[d[ck&(day==i)].mean()*100 for i in range(5)]
    ch=(new!=r3); on=np.mean([(e,i) in slate for e,i in zip(ev.event_id.values[ch&ck],new[ch&ck])]) if (ch&ck).sum() else np.nan
    diff=d[ck].mean()*100
    if verbose: print(f"{name:34s} diff {diff:+.2f} (SE {se:.2f}, z {diff/se if se>0 else 0:+.1f}) halves {parts[0]:+.2f}/{parts[1]:+.2f} days {' '.join(f'{v:+.2f}' for v in dd)} changed {ch.sum()} onslate {on:.2f}")
    return diff,se
