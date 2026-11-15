from lib import *
fb=pd.read_parquet("r2in/feedback_long.parquet")
cl=fb[fb.clicked==1].groupby(["user_id","itemID"]).size()
top=cl.groupby("user_id").max(); tot=cl.groupby("user_id").sum(); nd=cl.groupby("user_id").size()
c["top"]=c.user_id.map(top).fillna(0); c["tot"]=c.user_id.map(tot).fillna(0); c["nd"]=c.user_id.map(nd).fillna(0)
c["d"]=c.day.astype(int); c["hit"]=(base==c.ci).astype(float)
A="itm_80aaf0d0c7b07f6e4f37baa26c3e94ad"; B="itm_ec1704e050af0e1a5138d716efb34042"
sh=set(zip(fb.user_id, fb.itemID))
c["A"]=(c.ci==A).astype(float); c["B"]=(c.ci==B).astype(float)
c["sA"]=[(u,A) in sh for u in c.user_id]; c["sB"]=[(u,B) in sh for u in c.user_id]
m=c[(c.pre_n.fillna(0)==0)&(c.seg=="warm")]
print("r1born warm by total r1 clicks (tot) x day<=1 / day>=2")
m=m.assign(tb=pd.cut(m.tot,[0,1,2,3,5,8,15]), early=m.d<=0)
print(m[~m.sA].groupby(["tb","early"],observed=True).agg(n=("hit","size"), users=("user_id","nunique"), hit=("hit","mean"), A=("A","mean"), B=("B","mean")).round(3).to_string())
m2=c[(c.pre_n.fillna(0)>0)&(c.seg=="warm")]
m2=m2.assign(tb=pd.cut(m2.tot,[0,1,2,3,5,8,40]), early=m2.d<=0)
print("pre users warm"); print(m2[~m2.sA].groupby(["tb","early"],observed=True).agg(n=("hit","size"), users=("user_id","nunique"), hit=("hit","mean"), A=("A","mean"), B=("B","mean")).round(3).to_string())
