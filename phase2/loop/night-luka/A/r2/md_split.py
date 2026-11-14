# Area A r2: missdecay (m,d) for LOW-propensity known users only; rest keep r3 (m=.1,d=.1). Official-scale + realised, round-2 labels.
# usage: python md_split.py select|confirm [group m d]
import pandas as pd, numpy as np, hashlib, sys, json
B="C:/Users/luka/Documents/Huawei/"
S="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/"
A="C:/ta/night-luka/phase2/loop/night-luka/A/"
lo=1736812800
I=B+"phase-2-round-2-input/"
cat=pd.read_csv(I+"catalog.csv").set_index("itemID")
fb=pd.read_parquet(I+"feedback_long.parquet"); fb=fb[fb.timestamp<lo]
x=pd.read_pickle(A+"r1/rows2.pkl").merge(pd.read_pickle(A+"r1/pclick2.pkl")[["rowid","p"]],on="rowid")
x["r3"]=x.rowid.map(pd.read_csv(S+"r3test2/p_miss.csv").set_index("rowid").itemID)
x["h"]=x.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
# per user, per clicked item state (history is entirely before the round -> state fixed for all the user's rows)
ev=fb.groupby("event_id").agg(user_id=("user_id","first"),ts=("timestamp","first")).reset_index()
ev["j"]=ev.sort_values(["user_id","ts","event_id"]).groupby("user_id").cumcount()   # event order within user (as solution: sorted by time)
fbj=fb.merge(ev[["event_id","j"]],on="event_id")
clk=fbj[fbj.clicked==1].groupby(["user_id","itemID"]).agg(c=("clicked","size"),lastc=("j","max")).reset_index()
shw=fbj.groupby(["user_id","itemID"]).agg(s=("j","size")).reset_index()
st=clk.merge(shw,on=["user_id","itemID"],how="left")
# since = displays (without click) after the last click
aft=fbj.merge(clk[["user_id","itemID","lastc"]],on=["user_id","itemID"]); st=st.merge(aft[aft.j>aft.lastc].groupby(["user_id","itemID"]).size().rename("since").reset_index(),on=["user_id","itemID"],how="left")
st["since"]=st.since.fillna(0); st["vf"]=st.itemID.map(cat.valid_from); st["vt"]=st.itemID.map(cat.valid_to)
cand=x[["rowid","user_id","timestamp"]].merge(st,on="user_id"); cand=cand[(cand.vf<=cand.timestamp)&(cand.timestamp<cand.vt)].reset_index(drop=True)
def pick(m,d):
    num=cand.c-m*(cand.s-cand.c); sc=np.where(num>0,num/(1+d*cand.since),num)
    o=cand.assign(sc=sc).sort_values(["rowid","sc","lastc"],ascending=[True,False,False]).drop_duplicates("rowid")
    return x.rowid.map(o.set_index("rowid").itemID)
base=pick(0.1,0.1); warm=base.notna()
agree=(base[warm].astype(object)==x.r3[warm].astype(object)).mean()
w=pd.read_pickle(S+"r3disc/official/wq2.pkl"); qi=w.set_index(["event_id","itemID"]).q.to_dict(); yi=w.set_index(["event_id","itemID"]).clicked.to_dict()
def val(col):
    k=list(zip(x.event_id,col.astype(object))); q=np.array([qi.get(t,np.nan) for t in k],float); return np.nan_to_num(q),~np.isnan(q),np.array([yi.get(t,0) for t in k],float)
q0,on0,y0=val(x.r3); ck=(x.evclk==1).values; users=x.user_id.values
rate_t=x.rate[x.known==1].quantile(0.4); p_t=x.p[x.known==1].quantile(0.4)
GROUPS={"rate40":(x.known==1)&(x.rate<rate_t),"p40":(x.known==1)&(x.p<p_t)}
CELLS={"select":((x.h==0)&(x.day<=1)).values,"confirm":((x.h==1)&(x.day>=2)).values,
       "h0":(x.h==0).values,"h1":(x.h==1).values,"d01":(x.day<=1).values,"d24":(x.day>=2).values,"all":np.ones(len(x),bool)}
def se(v,den,cell):
    a=pd.Series(v*cell).groupby(users).sum().values; rng=np.random.default_rng(0); return 100*np.std([a[rng.integers(0,len(a),len(a))].sum()/den for _ in range(300)])
def evaluate(g,m,d,cells,shuffle=False):
    alt=pick(m,d); grp=GROUPS[g].values.copy()
    if shuffle:  # control: same number of users switched, chosen at random among known users
        uk=x.user_id[x.known==1].unique(); rng=np.random.default_rng(7); ng=x.user_id[grp].nunique(); sel=set(rng.choice(uk,ng,replace=False)); grp=x.user_id.isin(sel).values
    new=x.r3.astype(object).where(~(grp&alt.notna().values),alt.astype(object))
    q,on,y=val(new); ch=(new.astype(object)!=x.r3.astype(object)).values
    out={}
    for c in cells:
        cm=CELLS[c]; N=cm.sum(); C=(ck&cm).sum(); de=(q-q0)*cm; dr=(y-y0)*ck*cm
        out[c]=dict(off=100*de.sum()/N,off_se=se(q-q0,N,cm),real=100*dr.sum()/C,real_se=se((y-y0)*ck,C,cm),changed=int((ch&cm).sum()),onslate=float(on[ch&cm].mean()) if (ch&cm).sum() else np.nan)
    return out
if __name__=="__main__":
    print(f"reimplementation agrees with p_miss on {100*agree:.2f}% of warm rows ({warm.sum()}); rate_t {rate_t:.3f} p_t {p_t:.3f}; group rows rate40 {GROUPS['rate40'].sum()} p40 {GROUPS['p40'].sum()}")
    if sys.argv[1]=="select":
        res=[]
        for g in GROUPS:
            for m in (0.0,0.05,0.2,0.4):
                for d in (0.0,0.05,0.2,0.4):
                    o=evaluate(g,m,d,["select"])["select"]; res.append(dict(g=g,m=m,d=d,**o)); print(res[-1],flush=True)
        r=pd.DataFrame(res).sort_values("off",ascending=False); r.to_csv(A+"r2/select_grid.csv",index=False); print(r.head(8).round(3).to_string())
    else:
        g,m,d=sys.argv[2],float(sys.argv[3]),float(sys.argv[4])
        o=evaluate(g,m,d,list(CELLS)); print(json.dumps({k:{a:round(b,3) for a,b in v.items()} for k,v in o.items()},indent=0))
        s=evaluate(g,m,d,["confirm","all"],shuffle=True); print("SHUFFLED CONTROL",json.dumps({k:{a:round(b,3) for a,b in v.items()} for k,v in s.items()}))
