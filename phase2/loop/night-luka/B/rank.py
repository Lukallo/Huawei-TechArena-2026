# Round 2 of area B: stability of the new-user consensus ranking; window 1/2/5/10 d; clicks vs distinct clickers; fallback check.
import hashlib, numpy as np, pandas as pd
B="C:/Users/luka/Documents/Huawei/"; WIN={1:(1736380800,1736812800),2:(1736812800,1737244800)}
def se(d,u):
    g=pd.Series(d).groupby(u).sum().values; rng=np.random.default_rng(0); idx=rng.integers(0,len(g),(300,len(g))); return (g[idx].sum(1)/len(d)*100).std()
def ranking(fb,days,how):
    tmax=fb.timestamp.max(); f=fb[(fb.clicked==1)&(fb.timestamp>=tmax-days*86400)]
    s=f.itemID.value_counts() if how=="clicks" else f.groupby("itemID").user_id.nunique().sort_values(ascending=False)
    return s
for r in (1,2):
    fb=pd.read_parquet(B+f"phase-2-round-{r}-input/feedback_long.parquet"); cat=pd.read_parquet(B+f"phase-2-round-{r}-input/catalog.parquet").set_index("itemID")
    vf,vt=cat.valid_from.to_dict(),cat.valid_to.to_dict(); lo,hi=WIN[r]
    x=pd.read_pickle(f"rows_r{r}.pkl").drop_duplicates("rowid"); n=x[x.new].copy(); c=n[n.clk==1]
    print(f"===== ROUND {r}: new-user rows {len(n)}, clicked {len(c)}; feedback {fb.timestamp.min()}..{fb.timestamp.max()} ({(fb.timestamp.max()-fb.timestamp.min())/86400:.1f} d)")
    base=None
    for how in ("clicks","users"):
        for days in (1,2,5,10):
            s=ranking(fb,days,how); top=list(s.index[:50])
            pick=[next((i for i in top if i in vf and vf[i]<=t<vt[i]),None) for t in c.timestamp]
            h=(pd.Series(pick,index=c.index)==c.ci).astype(float).values
            if base is None: base=h
            d=h-base
            valid_at_lo=[i for i in top if i in vf and vf[i]<=lo<vt[i]][:3]
            print(f"  {how:6s} {days:2d}d top3 "+", ".join(f"{i[-8:]} {int(s[i])}" for i in top[:3])+f" | valid@start #1/#2 {valid_at_lo[0][-8:]} {int(s[valid_at_lo[0]])} / {valid_at_lo[1][-8:]} {int(s[valid_at_lo[1]])}"
                  f" | picks {pd.Series(pick).str[-8:].value_counts().to_dict()} | new-user hit {100*h.mean():.2f} vs clicks-1d {100*d.mean():+.2f} ({se(d,c.user_id.values):.2f})")
    # oracle per row: best valid item in hindsight among candidates (top-20 by 5d clicks), per day of row
    s=ranking(fb,5,"clicks"); cand=list(s.index[:20])
    print("  hindsight per row-day (new users, clicked rows): rule pick hit vs best valid candidate hit [on-slate %]")
    pick5=pd.Series([next((i for i in cand if vf.get(i,1e18)<=t<vt.get(i,0)),None) for t in c.timestamp],index=c.index)
    for d in range(5):
        cd=c[c.day==d]; p=pick5[cd.index]; hr={}
        for i in cand:
            ok=(cd.timestamp>=vf.get(i,1e18))&(cd.timestamp<vt.get(i,0))
            if ok.all(): hr[i]=((cd.ci==i).mean(), np.mean([i in sl for sl in cd.slate]))
        b=max(hr,key=lambda i:hr[i][0])
        print(f"    day {d} n {len(cd)}: rule {p.str[-8:].value_counts().to_dict()} hit {100*(p==cd.ci).mean():.1f} | best {b[-8:]} {100*hr[b][0]:.1f} [on {100*hr[b][1]:.0f}%] | runner-up "+
              ", ".join(f"{i[-8:]} {100*v[0]:.1f}[{100*v[1]:.0f}%]" for i,v in sorted(hr.items(),key=lambda kv:-kv[1][0])[1:3]))
    # fallback at expiry, round 2: rows in the 24 h after 2387e0d5 expires vs alternatives
    exp=[i for i in cand if lo<vt.get(i,0)<hi]
    for i in exp[:3]:
        after=c[(c.timestamp>=vt[i])&(c.timestamp<vt[i]+86400)]
        if len(after)==0: continue
        p=pick5[after.index]; alts={j:(after.ci==j).mean() for j in cand if all(vf.get(j,1e18)<=t<vt.get(j,0) for t in after.timestamp)}
        bj=max(alts,key=alts.get)
        print(f"  expiry of {i[-8:]} (valid_to {vt[i]}, {(vt[i]-lo)/3600:.0f} h into round): next-24h new-user clicked rows {len(after)}; fallback {p.str[-8:].value_counts().to_dict()} hit {100*(p==after.ci).mean():.1f}; best valid {bj[-8:]} {100*alts[bj]:.1f}")
# round-3 projection: feedback for round 3 = round-2 feedback + round-2 labels (window)
lab=pd.read_csv(B+"phase-2-round-2-labels.csv"); lab=lab[(lab.timestamp>=WIN[2][0])&(lab.timestamp<WIN[2][1])]
fb3=pd.concat([pd.read_parquet(B+"phase-2-round-2-input/feedback_long.parquet"),lab],ignore_index=True)
cat2=pd.read_parquet(B+"phase-2-round-2-input/catalog.parquet").set_index("itemID")
print("===== ROUND 3 projection (r2 feedback + r2 labels; validity unknown: r2 catalog clips valid_to at the r2 end)")
for how in ("clicks","users"):
    for days in (1,2,5,10):
        s=ranking(fb3,days,how); t5=s.index[:5]
        print(f"  {how:6s} {days:2d}d: "+", ".join(f"{i[-8:]} {int(s[i])} (r2 valid_to {'end' if cat2.valid_to.get(i,0)>=WIN[2][1] else cat2.valid_to.get(i,'n/a')})" for i in t5)+f" | #2/#1 {s.iloc[1]/s.iloc[0]:.2f}")
# last-day share of each top item's clicks: is #1 still rising or fading at the round end?
s=ranking(fb3,5,"clicks"); lab["d"]=(lab.timestamp-WIN[2][0])//86400
print("  r2 clicks per day for the projected top 4 (all users):")
for i in s.index[:4]: print(f"    {i[-8:]} "+" ".join(str(int(v)) for v in lab[(lab.clicked==1)&(lab.itemID==i)].groupby("d").size().reindex(range(5),fill_value=0)))
