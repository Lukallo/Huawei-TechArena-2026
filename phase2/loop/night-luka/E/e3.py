# round 2: out-of-fold q for our ours-only picks (test rows excluded from training) vs outcome
import os, sys; E=os.getcwd(); os.chdir("C:/ta/night-luka/phase2/loop/night-luka/R"); sys.path.insert(0,".")
from lib import *
sys.path.insert(0,E); from calib import report
import lightgbm as lgb, warnings; warnings.filterwarnings("ignore")
e2=pd.read_pickle(E+"/ev2b.pkl").set_index("rowid")
c=cand; c["c_log"]=c.c-c.c_game; c["M"]=c.s-c.c; c["sc"]=md(.1,.1)
c["rk"]=c.groupby("rowid").sc.rank(ascending=False,method="first"); c["ncand"]=c.groupby("rowid").itemID.transform("size")
c["on"]=np.array([(e,i) in slate for e,i in zip(c.event_id,c.itemID)]); c["y"]=(c.itemID==c.ci).astype(int)
n=lab.groupby("event_id").size(); c["nother"]=c.event_id.map(n).values-c.on.astype(int)
F=["c","c_game","c_log","s","s_ck","since","since_ck","age","hr","ncand","rk","nother","k"]
c["ours"]=c.rowid.map(e2.OURS).values; c["n_cf"]=c.rowid.map(e2.n_cf).values; c["n_cf_on"]=c.rowid.map(e2.n_cf_on).values
isp=(c.itemID==c.ours)
c["only"]=isp&(c.n_cf>=2)&(c.n_cf_on==0)          # ours-only proxy (validated: 4.3 % false positive)
c["riv"]=isp&(c.n_cf>=1)&(c.n_cf_on==c.n_cf)       # rival-offered control
test_ev=set(c.loc[c.only&(c.clicked==1),"event_id"])
print("ours-only clicked rows where our pick is a q-candidate:",(c.only&(c.clicked==1)).sum(),"; control rival-offered:",(c.riv&(c.clicked==1)).sum())
P=dict(objective="binary",learning_rate=0.03,num_leaves=31,min_data_in_leaf=100,verbose=-1)
c["q_x"]=np.nan; c["q_orig"]=np.nan
for h in (0,1):
    base=(c.half!=h)&c.on&(c.clicked==1)
    for col,tr in (("q_orig",c[base]),("q_x",c[base&~c.event_id.isin(test_ev)])):
        m=lgb.train(P,lgb.Dataset(tr[F].astype(float),tr.y),300); te=c.half==h; c.loc[te,col]=m.predict(c.loc[te,F].astype(float))
# also fully out-of-sample for the test rows: train on ALL non-test rows (both halves) -> 'q_all'
tr=c[c.on&(c.clicked==1)&~c.event_id.isin(test_ev)]; m=lgb.train(P,lgb.Dataset(tr[F].astype(float),tr.y),300); c["q_all"]=m.predict(c[F].astype(float))
g=c.user_id.values; out=[]
T=c[c.only&(c.clicked==1)]
for col in ("q_x","q_orig","q_all"): out.append(report(f"R2 ours-only picks [{col}]",T[col],T.y,T.user_id))
T2=c[c.riv&(c.clicked==1)]; out.append(report("R2 control: rival-offered picks [q_x]",T2.q_x,T2.y,T2.user_id))
T3=c[c.on&(c.clicked==1)&~c.event_id.isin(test_ev)]; out.append(report("R2 all on-slate cands (train domain) [q_x]",T3.q_x,T3.y,T3.user_id))
# day split and q deciles on test
T=T.assign(day=(T.hr//24).astype(int))
for nm,m_ in (("day0",T.hr<24),("days1-4",T.hr>=24),("half0",T.half==0),("half1",T.half==1)): out.append(report(f"R2 ours-only {nm} [q_x]",T[m_].q_x,T[m_].y,T[m_].user_id))
print(T.assign(b=pd.qcut(T.q_x,5)).groupby("b",observed=True).agg(q=("q_x","mean"),y=("y","mean"),n=("y","size")).round(3).T.to_string())
# off-slate candidates (what the correction values) vs our test rows: feature comparison
off=c[~c.on&(c.clicked==1)]
print("feature means: off-slate cands vs ours-only test vs rival-offered");print(pd.DataFrame({"off":off[F+["q_x"]].mean(),"only":T[F+["q_x"]].mean(),"riv":T2[F+["q_x"]].mean()}).round(2).T.to_string())
pd.DataFrame(out).to_csv(E+"/calib_r2.csv",index=False)
c[["rowid","event_id","user_id","itemID","on","y","clicked","q_x","q_orig","half","hr"]].to_pickle(E+"/c_r2.pkl")
