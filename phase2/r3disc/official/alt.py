import pandas as pd, numpy as np
from load import B
r=2
w=pd.read_pickle("wq2.pkl"); ev=pd.read_pickle("evq2.pkl")
qi=w.set_index(["event_id","itemID"]).q.to_dict(); yi=w.set_index(["event_id","itemID"]).clicked.to_dict()
xp=pd.read_csv(B+"phase-2-round-2-input/x_pred.csv").drop_duplicates(["user_id","timestamp"])
ev=ev.merge(xp,on=["user_id","timestamp"]); ck=ev.evclk==1
def boot(x,users,den):
    a=pd.Series(x).groupby(users.values).sum().values; rng=np.random.default_rng(0); return 100*np.std([a[rng.integers(0,len(a),len(a))].sum()/den for _ in range(300)])
print("R2 alternative offer files vs submitted r2ad (paired differences; off-slate = loss, lower bound)")
for nm in ("r2alt","r2m4","r2riv"):
    o=pd.read_csv(B+f"wt_data2/venue_data/round-2/r2_ours_submitted_model_{nm}.csv").set_index("rowid").itemID
    it=ev.rowid.map(o); k=pd.MultiIndex.from_arrays([ev.event_id,it])
    q=pd.Series(k.map(qi),index=ev.index); y=pd.Series(k.map(yi),index=ev.index); on=q.notna(); diff=(it!=ev.ours)
    dr=(y.fillna(0)-ev.win)[ck]; de=q.fillna(0)-ev.q_ours
    both=on&diff
    print(f" {nm}: differs on {diff.sum()} rows, on-slate {100*on.mean():.1f}% of all rows ({100*on[diff].mean():.1f}% of differing) | realised scale {100*dr.sum()/ck.sum():+.2f} (SE {boot(dr.values,ev.user_id[ck],ck.sum()):.2f}) | official scale {100*de.sum()/len(ev):+.2f} (SE {boot(de.values,ev.user_id,len(ev)):.2f})"
          f" | on-slate differing rows only: realised {100*(y-ev.win)[both&ck].sum()/ck.sum():+.2f}, official {100*(q-ev.q_ours)[both].sum()/len(ev):+.2f}")
# headroom by number of valid past clicks info: past clicks of user in input feedback
fb=pd.read_parquet(B+"phase-2-round-2-input/feedback_long.parquet"); uc=fb.groupby("user_id").clicked.sum()
ev["hist"]=pd.cut(ev.user_id.map(uc).fillna(-1),[-2,-0.5,0.5,2.5,5.5,10.5,1e9],labels=["new user","0 clicks","1-2","3-5","6-10","11+"])
mx=w.groupby("event_id").q.max(); ev["q_best"]=ev.event_id.map(mx)
t=ev.groupby("hist",observed=True).apply(lambda d:pd.Series({"row_share":len(d)/len(ev),"click_share":(d.evclk==1).sum()/ck.sum(),"click_rate":(d.evclk==1).mean(),"mean_n":d.n.mean()/100,
   "realised_win|click":d.win[d.evclk==1].mean(),"E_q_ours":d.q_ours.mean(),"E_q_mode2":d.q_m2.mean(),"E_q_best_on_slate":d.q_best.mean(),"headroom_pts_official":(d.q_best-d.q_ours).sum()/len(ev)}))
print("\nR2 by user's clicks in the round-2 input feedback (all x100 except mean_n):"); print((100*t).round(1).to_string())
# is the on-slate best item different on no-click vs clicked rows? share of rows where ours is the model-best
print("ours is model-best item: clicked rows",round((ev.q_ours>=ev.q_best-1e-9)[ck].mean(),3),"no-click rows",round((ev.q_ours>=ev.q_best-1e-9)[~ck].mean(),3))
