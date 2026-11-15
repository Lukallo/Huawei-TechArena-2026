# Q2 exploration: alternative picks on round-2 rows, valued with the official-scale estimator (q on labelled slate; off-slate=0)
import pandas as pd, numpy as np, hashlib
B="C:/Users/luka/Documents/Huawei/"
S="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/"
OUT="C:/ta/night-luka/phase2/loop/night-luka/A/r1/"
lo=1736812800
I=B+"phase-2-round-2-input/"
cat=pd.read_csv(I+"catalog.csv").set_index("itemID")
fb=pd.read_parquet(I+"feedback_long.parquet"); fb=fb[fb.timestamp<lo]
x=pd.read_pickle(OUT+"pclick2.pkl")
r3=pd.read_csv(S+"r3test2/p_miss.csv").set_index("rowid").itemID; x["r3"]=x.rowid.map(r3)
# ---- alternatives
tmax=fb.timestamp.max(); rec=fb[fb.timestamp>=tmax-5*86400]
def first_valid(rank, ts):
    vf=cat.valid_from.reindex(rank).values; vt=cat.valid_to.reindex(rank).values
    out=np.empty(len(ts),dtype=object)
    for i,t in enumerate(ts):
        ok=np.nonzero((vf<=t)&(t<vt))[0]; out[i]=rank[ok[0]] if len(ok) else None
    return out
rk_clk=rec[rec.clicked==1].itemID.value_counts().index[:200].tolist()
rk_show=rec.itemID.value_counts().index[:200].tolist()
x["CONS"]=first_valid(rk_clk,x.timestamp.values)
x["SHOWCONS"]=first_valid(rk_show,x.timestamp.values)
def per_user_mostvalid(cnt):  # cnt: user_id,itemID,c,(last) -> most c valid at row time, tie -> last
    m=x[["rowid","user_id","timestamp"]].merge(cnt,on="user_id")
    m=m[(m.itemID.map(cat.valid_from)<=m.timestamp)&(m.timestamp<m.itemID.map(cat.valid_to))]
    m=m.sort_values(["rowid","c","last"],ascending=[True,False,False]).drop_duplicates("rowid")
    return x.rowid.map(m.set_index("rowid").itemID)
us=fb.groupby(["user_id","itemID"]).agg(c=("clicked","size"),last=("timestamp","max")).reset_index()
x["USHOW"]=per_user_mostvalid(us)
# rival offers to the user in round 1: displayed items minus our round-1 offer on that row
x1=pd.read_csv(B+"phase-2-round-1-input/x_pred.csv"); o1=pd.read_csv(B+"wt_data2/venue_data/round-1/r1_ours_submitted_model_r1sf.csv").rename(columns={"itemID":"ours"})
x1=x1.merge(o1,on="rowid")
f1=fb[fb.timestamp>=1736380800].merge(x1[["user_id","timestamp","ours"]],on=["user_id","timestamp"],how="left")
f1=f1[f1.itemID!=f1.ours]
uv=f1.groupby(["user_id","itemID"]).agg(c=("clicked","size"),last=("timestamp","max")).reset_index()
x["URIV"]=per_user_mostvalid(uv)
# rivals' offers to the user incl. clicks weight: clicked-by-anyone popularity among items shown to that user
x.to_pickle(OUT+"alts2.pkl")
# ---- valuation
w=pd.read_pickle(S+"r3disc/official/wq2.pkl"); qi=w.set_index(["event_id","itemID"]).q.to_dict(); yi=w.set_index(["event_id","itemID"]).clicked.to_dict()
def val(col):
    k=list(zip(x.event_id,x[col].astype(object)))
    q=np.array([qi.get(t,np.nan) for t in k],float); y=np.array([yi.get(t,0) for t in k],float)
    return np.nan_to_num(q),~np.isnan(q),y
ck=(x.evclk==1).values; N=len(x); C=ck.sum(); x["h"]=x.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
users=x.user_id.values
def se(v,den):
    a=pd.Series(v).groupby(users).sum().values; rng=np.random.default_rng(0); return 100*np.std([a[rng.integers(0,len(a),len(a))].sum()/den for _ in range(200)])
q0,on0,y0=val("r3")
print(f"r3: official-scale {100*q0.mean():.2f}, realised {100*y0[ck].mean():.2f}, on-slate {100*on0.mean():.1f}%  (clicked rows q {100*q0[ck].mean():.2f})")
x["dec"]=pd.qcut(x.p,10,labels=False); x["seg"]=np.where(x.known==0,"new",np.where(x.nvalid>0,"warm","cold"))
for col in ("CONS","SHOWCONS","USHOW","URIV"):
    q,on,y=val(col); ch=(x[col].astype(object)!=x.r3.astype(object)).values&x[col].notna().values
    print(f"\n== {col}: differs on {ch.sum()} rows, alt on-slate there {100*on[ch].mean():.1f}%, r3 on-slate there {100*on0[ch].mean():.1f}%")
    rows=[]
    for g,d in [("dec",k) for k in range(10)]+[("seg",s) for s in ("new","warm","cold")]:
        m=(x[g]==d).values&ch
        de=(q-q0)*m; dr=(y-y0)*ck*m; dq_ck=de[ck].sum()/C
        rows.append(dict(stratum=f"{g}={d}",n=m.sum(),off_pts=100*de.sum()/N,off_se=se(de,N),real_pts=100*dr.sum()/C,real_se=se(dr,C),
                         off_on_clicked_per_click=100*dq_ck,mean_q_alt=q[m].mean() if m.sum() else np.nan,mean_q_r3=q0[m].mean() if m.sum() else np.nan))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
