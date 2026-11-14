# Headroom: best on-slate item (by q) minus r3 pick, per click-propensity quintile, click vs no-click rows; what the argmax item is (from INPUT)
import pandas as pd, numpy as np
B="C:/Users/luka/Documents/Huawei/"
S="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/"
OUT="C:/ta/night-luka/phase2/loop/night-luka/A/r1/"
lo=1736812800
x=pd.read_pickle(OUT+"alts2.pkl"); x["bin"]=pd.qcut(x.p,5,labels=False)
w=pd.read_pickle(S+"r3disc/official/wq2.pkl")
qi=w.set_index(["event_id","itemID"]).q.to_dict()
x["q0"]=[qi.get(t,0.0) for t in zip(x.event_id,x.r3.astype(object))]
best=w.sort_values(["event_id","q"],ascending=[True,False]).drop_duplicates("event_id").set_index("event_id")
x["qbest"]=x.event_id.map(best.q); x["ibest"]=x.event_id.map(best.itemID)
fb=pd.read_parquet(B+"phase-2-round-2-input/feedback_long.parquet"); fb=fb[fb.timestamp<lo]
uc=set(zip(fb[fb.clicked==1].user_id,fb[fb.clicked==1].itemID)); ush=set(zip(fb.user_id,fb.itemID))
x["bkind"]=["same" if b==a else ("past click" if (u,b) in uc else ("shown" if (u,b) in ush else "never shown")) for u,a,b in zip(x.user_id,x.r3.astype(object),x.ibest)]
ck=x.evclk==1; x["gap"]=x.qbest-x.q0
print("headroom per row (mean qbest - q_r3), share of rows where r3 is not the argmax, by click-propensity quintile")
for b in range(5):
    m=x.bin==b
    print(f" q{b}: clicked gap {x.gap[m&ck].mean():.3f} | no-click gap {x.gap[m&~ck].mean():.3f} | r3 not argmax {100*(x.bkind[m]!='same').mean():.1f}% | argmax kind among those:",
          (x.bkind[m&(x.bkind!='same')].value_counts(normalize=True)*100).round(1).to_dict())
print("total headroom pts (official, all rows):",round(100*x.gap.mean(),2),"of which no-click rows",round(100*x.gap[~ck].sum()/len(x),2))
