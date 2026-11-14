import pandas as pd, numpy as np
for r in (1,2):
    w=pd.read_pickle(f"wq{r}.pkl"); ev=pd.read_pickle(f"evq{r}.pkl")
    g=w.groupby("event_id"); mx=g.q.max(); mn=g.q.min(); n=g.size(); ck=g.evclk.first()==1
    print(f"R{r} OFFICIAL-scale (all rows) bounds for a team always on the slate: best item {100*mx.mean():.1f} | random slate item {100*(1/n).mean():.1f} | worst item {100*mn.mean():.1f}")
    # realised-scale analogues: pick model-best item, realised
    w["best"]=w.q==g.q.transform("max")
    c=w[w.evclk==1]; print(f"   REALISED-scale: model-best item wins {100*(c.best&(c.clicked==1)).sum()/ck.sum():.1f} | random {100*(1/n[ck]).mean():.1f}")
    print(f"   mode 2 whole policy, official scale (model, on-slate rows; off-slate=ours-kept): ours {100*ev.q_ours.mean():.2f} -> mode2 {100*np.where(ev.m2_on,ev.q_m2,0).mean():.2f} (m2 on slate {100*ev.m2_on.mean():.1f}%)")
    # row vs click weight by user click propensity
    u=ev.groupby("user_id").evclk.mean(); ev["ub"]=pd.cut(ev.user_id.map(u),[-1,0.2,0.4,0.6,1.01],labels=["<=3/15 clicks","4-6","7-9",">=10"])
    t=ev.groupby("ub",observed=True).apply(lambda d:pd.Series({"row_share":len(d)/len(ev),"click_share":(d.evclk==1).sum()/ck.sum(),"realised_win|click":d.win[d.evclk==1].mean(),"E_q_allrows":d.q_ours.mean(),"mean_n":d.n.mean()/100}))
    print((100*t).round(1).to_string())
    if r==2:
        d=ev[ev.m2f!=ev.ours]; print("   R2 rows where ours != mode2:",len(d),"| by n:",d.n.clip(upper=6).value_counts().sort_index().to_dict(),"| click rate",round((d.evclk==1).mean(),3),"| q_ours",round(d.q_ours.mean(),3),"q_m2",round(d.q_m2.mean(),3))
