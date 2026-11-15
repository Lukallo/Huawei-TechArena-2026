# round 1 replication: same proxy validation (unsubmitted venue-v2.1 picks) + q calibration on our r1sf ours-only picks
import pandas as pd, numpy as np, hashlib, sys
sys.path.insert(0,"."); from proxy import other_rows; from calib import report
import lightgbm as lgb, warnings; warnings.filterwarnings("ignore")
B="C:/Users/luka/Documents/Huawei/"; I=B+"phase-2-round-1-input/"; V=B+"wt_data2/venue_data/round-1/"
cat=pd.read_csv(I+"catalog.csv").set_index("itemID")
fb=pd.read_csv(I+"feedback_long.csv"); x=pd.read_csv(I+"x_pred.csv"); lab=pd.read_csv(B+"phase-2-round-1-labels.csv")
T0=x.timestamp.min(); x=x.sort_values(["user_id","timestamp"]); x["k"]=x.groupby("user_id").cumcount(); x["hr"]=(x.timestamp-T0)/3600
ev=lab.groupby("event_id").agg(user_id=("user_id","first"),timestamp=("timestamp","first"),clicked=("clicked","max"),n=("itemID","size")).reset_index()
ev=ev.merge(lab[lab.clicked==1][["event_id","itemID"]].rename(columns={"itemID":"ci"}),on="event_id",how="left").merge(x,on=["user_id","timestamp"]).drop_duplicates("rowid")
ev["half"]=ev.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
ev["OURS"]=ev.rowid.map(pd.read_csv(V+"r1_ours_submitted_model_r1sf.csv").set_index("rowid").itemID)
ev["alt"]=ev.rowid.map(pd.read_csv(V+"r1_ours_model_r1_venue-v2.1.csv").set_index("rowid").itemID)
slate=set(zip(lab.event_id,lab.itemID)); ev["on_ours"]=[(e,i) in slate for e,i in zip(ev.event_id,ev.OURS)]
print("R1 rows",len(ev),"our pick on slate",ev.on_ours.mean().round(4),"slate n",ev.n.mean().round(2))
d=ev[ev.alt!=ev.OURS][["rowid","event_id","user_id","timestamp","alt"]].copy(); d["on"]=[(e,i) in slate for e,i in zip(d.event_id,d.alt)]
a=other_rows(ev,lab,cat,"alt").rename(columns={"X":"alt"}); d=d.merge(a,on=["user_id","alt"],how="left").fillna({"n_cf":0,"n_cf_on":0}); d["n_o"]=d.n_cf-1; d["n_o_on"]=d.n_cf_on-d.on
t=d[d.n_o>=2]; print("R1 validation (venue-v2.1 picks not offered by us): differing rows %d on-slate %.3f; P(on | absent on all >=2 other cf rows) %.3f n %d; P(on | present on all) %.3f n %d"%(
    len(d),d.on.mean(),t[t.n_o_on==0].on.mean(),(t.n_o_on==0).sum(),t[t.n_o_on==t.n_o].on.mean(),(t.n_o_on==t.n_o).sum()))
a=other_rows(ev,lab,cat,"OURS").rename(columns={"X":"OURS"}); ev=ev.merge(a,on=["user_id","OURS"],how="left").fillna({"n_cf":0,"n_cf_on":0})
# history state (lib.py logic)
fe=fb.groupby("event_id").agg(user_id=("user_id","first"),ts=("timestamp","first"),eclk=("clicked","max")).reset_index()
fe["j"]=fe.sort_values(["user_id","ts","event_id"]).groupby("user_id").cumcount(); fe["J"]=fe.groupby("user_id").j.transform("max")
fbj=fb.merge(fe[["event_id","j","J","eclk","ts"]],on="event_id")
clk=fbj[fbj.clicked==1].groupby(["user_id","itemID"]).agg(c=("clicked","size"),lastc=("j","max"),c_game=("ts",lambda s:(s>=T0-5*86400).sum())).reset_index()
shw=fbj.groupby(["user_id","itemID"]).agg(s=("j","size"),s_ck=("eclk","sum")).reset_index(); st=clk.merge(shw,on=["user_id","itemID"],how="left")
aft=fbj.merge(clk[["user_id","itemID","lastc"]],on=["user_id","itemID"]); aft=aft[aft.j>aft.lastc]
st=st.merge(aft.groupby(["user_id","itemID"]).agg(since=("j","size"),since_ck=("eclk","sum")).reset_index(),on=["user_id","itemID"],how="left").fillna({"since":0,"since_ck":0})
st=st.merge(fe.groupby("user_id").J.first().reset_index(),on="user_id"); st["age"]=st.J-st.lastc
st["vf"]=st.itemID.map(cat.valid_from); st["vt"]=st.itemID.map(cat.valid_to)
c=ev[["rowid","event_id","user_id","timestamp","k","hr","clicked","ci","half","OURS","n_cf","n_cf_on","n"]].merge(st,on="user_id")
c=c[(c.vf<=c.timestamp)&(c.timestamp<c.vt)].reset_index(drop=True)
num=c.c-.1*(c.s-c.c); c["sc"]=np.where(num>0,num/(1+.1*c.since),num); c["c_log"]=c.c-c.c_game
c["rk"]=c.groupby("rowid").sc.rank(ascending=False,method="first"); c["ncand"]=c.groupby("rowid").itemID.transform("size")
c["on"]=np.array([(e,i) in slate for e,i in zip(c.event_id,c.itemID)]); c["y"]=(c.itemID==c.ci).astype(int); c["nother"]=c.n-c.on.astype(int)
F=["c","c_game","c_log","s","s_ck","since","since_ck","age","hr","ncand","rk","nother","k"]
isp=c.itemID==c.OURS; c["only"]=isp&(c.n_cf>=2)&(c.n_cf_on==0); c["riv"]=isp&(c.n_cf>=1)&(c.n_cf_on==c.n_cf)
print("R1 cand rows",len(c),"c_game share>0 %.3f"%(c.c_game>0).mean(),"; ours-only clicked q-candidate rows",(c.only&(c.clicked==1)).sum(),"control",(c.riv&(c.clicked==1)).sum())
print("R1 our picks that are past-click candidates: %.3f of rows"%(ev.rowid.isin(c[isp].rowid)).mean(), "; ours-only proxy rows (any item)",((ev.n_cf>=2)&(ev.n_cf_on==0)).sum())
test_ev=set(c.loc[c.only&(c.clicked==1),"event_id"])
P=dict(objective="binary",learning_rate=0.03,num_leaves=31,min_data_in_leaf=100,verbose=-1); c["q_x"]=np.nan
for h in (0,1):
    tr=c[(c.half!=h)&c.on&(c.clicked==1)&~c.event_id.isin(test_ev)]; m=lgb.train(P,lgb.Dataset(tr[F].astype(float),tr.y),300); te=c.half==h; c.loc[te,"q_x"]=m.predict(c.loc[te,F].astype(float))
out=[]; T=c[c.only&(c.clicked==1)]
out.append(report("R1 ours-only picks [q_x]",T.q_x,T.y,T.user_id))
for nm,m_ in (("day0",T.hr<24),("days1-4",T.hr>=24)):
    if m_.sum()>30: out.append(report(f"R1 ours-only {nm} [q_x]",T[m_].q_x,T[m_].y,T[m_].user_id))
T2=c[c.riv&(c.clicked==1)]; out.append(report("R1 control rival-offered [q_x]",T2.q_x,T2.y,T2.user_id))
T3=c[c.on&(c.clicked==1)&~c.event_id.isin(test_ev)]; out.append(report("R1 train domain [q_x]",T3.q_x,T3.y,T3.user_id))
print(T.assign(b=pd.qcut(T.q_x,5,duplicates="drop")).groupby("b",observed=True).agg(q=("q_x","mean"),y=("y","mean"),n=("y","size")).round(3).T.to_string())
print("R1 test rows hr mean %.1f, day0 n %d"%(T.hr.mean(),(T.hr<24).sum()))
pd.DataFrame(out).to_csv("calib_r1.csv",index=False)
