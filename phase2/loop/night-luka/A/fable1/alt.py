import pandas as pd, numpy as np, hashlib
B="C:/Users/luka/Documents/Huawei/"
PM="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r3test2/p_miss.csv"
d=pd.read_pickle("dp2.pkl").drop_duplicates(["rowid","itemID"])
x=pd.read_csv(B+"phase-2-round-2-input/x_pred.csv",dtype={"timestamp":np.int64})
cat=pd.read_csv(B+"phase-2-round-2-input/catalog.csv")
fb=pd.read_parquet(B+"phase-2-round-2-input/feedback_long.parquet")
fb["timestamp"]=fb.timestamp.astype(np.int64)
T0=x.timestamp.min()
ui=fb.groupby(["user_id","itemID"]).agg(imp=("clicked","size"),clk=("clicked","sum"),last=("timestamp","max")).reset_index()
lc=fb[fb.clicked==1].groupby(["user_id","itemID"]).timestamp.max().rename("lastclk").reset_index()
ui=ui.merge(lc,how="left",on=["user_id","itemID"])
r5=fb[fb.timestamp>=T0-5*86400].groupby(["user_id","itemID"]).agg(imp5=("clicked","size"),clk5=("clicked","sum")).reset_index()
ui=ui.merge(r5,how="left",on=["user_id","itemID"]).fillna({"imp5":0,"clk5":0})
uc=fb.drop_duplicates("event_id").groupby("user_id").size().rename("u_ev0"); ucl=fb.groupby("user_id").clicked.sum().rename("u_clk0")
c=x.merge(ui,on="user_id").merge(cat,on="itemID"); c=c[(c.valid_from<=c.timestamp)&(c.timestamp<c.valid_to)]
def top(df,keys):
    return df.sort_values(keys,ascending=False).drop_duplicates("rowid").set_index("rowid").itemID
alts={"A_mostclk":top(c[c.clk>0],["clk","lastclk"]),"B_lastclk":top(c[c.clk>0],["lastclk"]),"C_mostimp5":top(c[c.imp5>0],["imp5","last"]),
      "C2_mostimp":top(c,["imp","last"]),"C3_lastshown":top(c,["last","imp"]),"F_clk5":top(c[c.clk5>0],["clk5","lastclk"])}
c["ctr"]=(c.clk+0.5)/(c.imp+2); alts["E_ctr"]=top(c[c.clk>0],["ctr"])
ev=d.drop_duplicates("rowid")[["rowid","user_id","c","k","day"]].set_index("rowid")
ev=ev.join(uc,on="user_id").join(ucl,on="user_id").fillna({"u_ev0":0,"u_clk0":0})
pn=d.set_index(["rowid","itemID"]).pn; ck=d.set_index(["rowid","itemID"]).clicked
base=pd.read_csv(PM).set_index("rowid").itemID.reindex(ev.index)
def sc(p):
    idx=pd.MultiIndex.from_arrays([ev.index,p.to_numpy()])
    return pn.reindex(idx).fillna(0).to_numpy(), ck.reindex(idx).fillna(0).to_numpy(), pn.reindex(idx).notna().to_numpy()
bp,bh,bon=sc(base)
cl=(ev.c==1).to_numpy()
print("p_miss: model all-rows %.2f, model clicked %.2f, realised %.2f, on-slate %.2f, noclick-model %.2f"%(bp.mean()*100,bp[cl].mean()*100,bh[cl].mean()*100,bon.mean()*100,bp[~cl].mean()*100))
ev["seg"]=np.where(ev.u_ev0==0,"new",np.where(ev.u_clk0==0,"k0",np.where(ev.u_clk0<=5,"k1-5",np.where(ev.u_clk0<=20,"k6-20","k21+"))))
ev["bp"]=bp;ev["bh"]=bh;ev["bon"]=bon
ev["oracle"]=d.groupby("rowid").pn.max().reindex(ev.index)
print(ev.groupby("seg").agg(n=("bp","size"),model=("bp","mean"),oracle=("oracle","mean"),clickrate=("c","mean"),k=("k","mean"),on=("bon","mean")).round(3))
print("k=1 share of rows by seg",ev.assign(k1=ev.k==1).groupby("seg").k1.mean().round(3).to_dict())
hf=ev.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2).to_numpy()
def rep(name,p,mask):
    q=base.copy(); m=mask&p.reindex(ev.index).notna().to_numpy(); q[m]=p.reindex(ev.index)[m]
    ap,ah,aon=sc(q); dm=(ap-bp); dr=(ah-bh)
    ch=(q!=base).to_numpy()
    def se(v,den):
        g=pd.Series(v).groupby(ev.user_id.to_numpy()).sum().to_numpy(); i=np.random.default_rng(0).integers(0,len(g),(300,len(g))); return (g[i].sum(1)/den*100).std()
    print(f"{name:22s} changed {ch.mean()*100:5.1f}% on-slate(changed) {aon[ch].mean()*100 if ch.any() else 0:5.1f}  d_model {dm.mean()*100:+.2f} (SE {se(dm,len(ev)):.2f}) halves {dm[hf==0].mean()*100:+.2f}/{dm[hf==1].mean()*100:+.2f} days01 {dm[(ev.day<=1).to_numpy()].mean()*100:+.2f} days24 {dm[(ev.day>=2).to_numpy()].mean()*100:+.2f} | d_real {dr[cl].mean()*100:+.2f} (SE {se(dr*cl,cl.sum()):.2f})")
    return q
allm=np.ones(len(ev),bool)
for n,p in alts.items():
    rep(n,p,allm)
    for s in ["k1-5","k6-20","k21+"]: rep(n+"@"+s,p,(ev.seg==s).to_numpy())
ev.to_pickle("ev2seg.pkl"); pd.to_pickle(alts,"alts.pkl")
