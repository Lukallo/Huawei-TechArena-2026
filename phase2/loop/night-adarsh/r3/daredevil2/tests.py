from lib import *
fb=pd.read_parquet("r2in/feedback_long.parquet")
cl=fb[fb.clicked==1].groupby(["user_id","itemID"]).size(); tot=cl.groupby("user_id").sum()
sh=set(zip(fb.user_id, fb.itemID))
c["tot"]=c.user_id.map(tot).fillna(0); c["d"]=c.day.astype(int)
A="itm_80aaf0d0c7b07f6e4f37baa26c3e94ad"; B="itm_ec1704e050af0e1a5138d716efb34042"; H034="itm_034de95054a99da3614748f30778e6cd"
rng=np.random.default_rng(1)
users=c.user_id.unique()
def shuf_users(mask):
    """control: apply the same switch to a random set of users of the same segment size"""
    us=c.user_id[mask].unique(); 
    return us
print("--- H0 sanity: optional built bits, IPW scale")
paired(load("p_early.csv"), label="warm_early_h36 vs 151")
print("--- H1 new users: skip items that expire mid-round (034de from row 0)")
p=base.copy(); m=(c.seg=="new"); p[m]=H034; paired(p, label="H1 new: 034de throughout")
p=base.copy(); p[m]=A; paired(p, label="H1b new: 3e94ad throughout")
print("--- H2 game-born weak favourite, early days -> fresh hit never shown")
gb=(c.pre_n.fillna(0)==0)&(c.seg=="warm")
sA=np.array([(u,A) in sh for u in c.user_id]); sB=np.array([(u,B) in sh for u in c.user_id])
for T in (2,5,15):
    for D in (0,1,4):
        m=gb&(c.tot<=T)&(c.d<=D)&~sA
        p=base.copy(); p[m]=A; paired(p, label=f"H2 gb tot<={T} d<={D} -> A (rows {m.sum()})")
m=gb&(c.tot<=5)&(c.d<=0)&~sB; p=base.copy(); p[m]=B; paired(p, label="H2 gb tot<=5 d0 -> B")
# control: same switch for pre-born warm users with tot<=5, day 0 (should be clearly negative = favourite matters) and random users
m=(c.pre_n.fillna(0)>0)&(c.seg=="warm")&(c.tot<=5)&(c.d<=0)&~sA; p=base.copy(); p[m]=A; paired(p, label="H2 ctl: pre-born tot<=5 d0 -> A")
gbu=c.user_id[gb&(c.tot<=5)].unique(); wu=c.user_id[c.seg=="warm"].unique(); ru=set(rng.choice(wu, len(gbu), replace=False))
m=c.user_id.isin(ru)&(c.d<=0)&~sA; p=base.copy(); p[m]=A; paired(p, label="H2 ctl: random warm users d0 -> A")
print("--- H3 activity-gated missdecay (m2 for low historical click-rate users)")
m2=load("p_m2.csv")
for thr in (0.1,0.2,0.3):
    p=base.copy(); m=(c.h_cr<=thr); p[m]=m2[m]; paired(p, label=f"H3 m2 if h_cr<={thr}")
print("--- H4 pre-only users (no game history): other rankers")
po=(c.r1_n.fillna(0)==0)&(c.seg=="warm")
for f in ("p_k4.csv","p_m2td.csv","p_md3.csv","p_md05.csv"):
    q=load(f); p=base.copy(); p[po]=q[po]; paired(p, label=f"H4 preonly -> {f}")
