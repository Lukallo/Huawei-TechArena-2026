# (a) estimator validation per click-propensity bin: r3 vs r2ad, q-diff vs realised diff on clicked rows; per-row gain click vs no-click
# (b) alternatives restricted to rows where the alt is ON the labelled slate (conditional, selected comparison)
import pandas as pd, numpy as np
B="C:/Users/luka/Documents/Huawei/"
S="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/"
OUT="C:/ta/night-luka/phase2/loop/night-luka/A/r1/"
x=pd.read_pickle(OUT+"alts2.pkl")
x["r2ad"]=x.rowid.map(pd.read_csv(B+"wt_data2/venue_data/round-2/r2_ours_submitted_model_r2ad.csv").set_index("rowid").itemID)
w=pd.read_pickle(S+"r3disc/official/wq2.pkl"); qi=w.set_index(["event_id","itemID"]).q.to_dict(); yi=w.set_index(["event_id","itemID"]).clicked.to_dict()
def val(col):
    k=list(zip(x.event_id,x[col].astype(object)))
    q=np.array([qi.get(t,np.nan) for t in k],float); y=np.array([yi.get(t,0) for t in k],float); return np.nan_to_num(q),~np.isnan(q),y
ck=(x.evclk==1).values; users=x.user_id.values
def se_mean(v,m):
    a=pd.Series(v*m).groupby(users).sum(); b=pd.Series(m.astype(float)).groupby(users).sum(); a,b=a.values,b.values
    rng=np.random.default_rng(0); s=[]
    for _ in range(200):
        i=rng.integers(0,len(a),len(a)); s.append(a[i].sum()/max(b[i].sum(),1))
    return np.std(s)
q0,on0,y0=val("r3"); qb,onb,yb=val("r2ad")
x["bin"]=pd.qcut(x.p,5,labels=False)
print("(a) r3 minus r2ad per click-propensity quintile: per-row mean q-diff on clicked rows vs realised diff on clicked rows; q-diff on no-click rows")
for b in range(5):
    m=(x.bin==b).values; d=q0-qb; dy=y0-yb
    print(f"  q{b}: click rate {ck[m].mean():.3f} | clicked: q-diff {d[m&ck].mean():+.4f} vs realised {dy[m&ck].mean():+.4f} (SE {se_mean(dy,m&ck):.4f}) | no-click: q-diff {d[m&~ck].mean():+.4f}")
d=q0-qb; print(f"  all: clicked q-diff {d[ck].mean():+.4f} realised {(y0-yb)[ck].mean():+.4f} | no-click q-diff {d[~ck].mean():+.4f}")
print("\n(b) alternatives where alt != r3 and alt ON slate (selected): mean q_alt - q_r3 per row; clicked rows realised diff")
for col in ("CONS","SHOWCONS","USHOW","URIV"):
    q,on,y=val(col); ch=(x[col].astype(object)!=x.r3.astype(object)).values&x[col].notna().values&on
    print(f"  {col}: {ch.sum()} rows")
    for b in range(5):
        m=ch&(x.bin==b).values
        if m.sum()<30: continue
        print(f"    q{b}: n {m.sum():5d} (clicked {(m&ck).sum():5d}) | q diff {np.mean((q-q0)[m]):+.4f} (SE {se_mean(q-q0,m):.4f}) | clicked q diff {np.mean((q-q0)[m&ck]):+.4f} realised {np.mean((y-y0)[m&ck]):+.4f} (SE {se_mean(y-y0,m&ck):.4f}) | no-click q diff {np.mean((q-q0)[m&~ck]):+.4f}")
