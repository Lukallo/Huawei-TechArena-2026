from lib import *
fb=pd.read_parquet("r2in/feedback_long.parquet")
sh=set(zip(fb.user_id, fb.itemID))
c["born"]=np.where(c.seg=="new","new",np.where(c.pre_n.fillna(0)==0,"r1born",np.where(c.r1_n.fillna(0)==0,"preonly","both")))
c["d"]=c.day.astype(int)
H={"3e94ad":"itm_80aaf0d0c7b07f6e4f37baa26c3e94ad","b34042":"itm_ec1704e050af0e1a5138d716efb34042","46987b":"itm_7ad0c193ba7c002a8af2147ae346987b","78e6cd":"itm_034de95054a99da3614748f30778e6cd"}
c["hit"]=(base==c.ci).astype(float)
for nm,it in H.items():
    c["w_"+nm]=(c.ci==it).astype(float); c["seen_"+nm]=[(u,it) in sh for u in c.user_id]
for seg in ("r1born","both","preonly"):
    for sg2 in ("warm","novalid"):
        m=c[(c.born==seg)&(c.seg==sg2)]
        if len(m)<200: continue
        print("==",seg,sg2,len(m))
        print(m.groupby("d").agg(n=("hit","size"), hit=("hit","mean"), **{k:("w_"+k,"mean") for k in H}).round(3).to_string())
        for nm in H:
            mm=m[~m["seen_"+nm]]
            print("  never-shown-before users only:",nm, len(mm), mm.groupby("d")["w_"+nm].mean().round(3).to_dict(), "p151 hit there", mm.groupby("d").hit.mean().round(3).to_dict())
# r1born warm: what does p151 offer, and hit by past-click count of pick
m=c[(c.born=="r1born")&(c.seg=="warm")]
print(base[m.index].str[-6:].value_counts().head(6).to_dict())
print(m.groupby(base[m.index].str[-6:]).hit.agg(["mean","size"]).sort_values("size").tail(6))
