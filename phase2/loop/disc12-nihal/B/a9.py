# a9: sweep warm_m (all rows, no early split) with the real r4fast code vs cand MD (m=.1) on r2 labels.
# BAR (pre-written): lever if dLB >= +0.3 pt at z>=2 with both halves > 0 and both-on h2h > 0; LB treats off-slate as 0 (lower bound).
import io, contextlib, sys
src=open('a8.py').read().split("res={}")[0]
exec(src)
base=cands['MD']; grid={'MD m.1 (ref)':{}, 'm.15':{'warm_m':.15}, 'm.2':{'warm_m':.2}, 'm.25':{'warm_m':.25}, 'm.3':{'warm_m':.3}, 'm.2 d.05':{'warm_m':.2,'warm_d':.05}, 'm.2 d.2':{'warm_m':.2,'warm_d':.2}, 'm.1 d.2':{'warm_d':.2}, 'm.1 d.05':{'warm_d':.05},
  'MDE (early36h m.2)':cands['MDE'], 'early 72h m.2':{'warm_early_h':72,'warm_early_m':.2,'warm_early_d':.1}}
res={}
for k,c in grid.items():
    s=dict(sol.SETTINGS); s.update(base); s.update(c); p=sol._picks(I,s).set_index('rowid').itemID
    pk=ev.rowid.astype(str).map(p).values; wv=key.reindex(pd.MultiIndex.from_arrays([ev.event_id.values,pk])).values
    res[k]=(pk,~np.isnan(wv),np.nan_to_num(wv))
b=res['MD m.1 (ref)']
for k,(pk,on,lb) in res.items():
    if k=='MD m.1 (ref)': continue
    d=lb-b[2]; se=boot(d,u); df=pk!=b[0]; bo=df&on&b[1]; ob=df&b[1]&~on
    print(f"{k:20s} LB {lb.mean():.4f} on {on.mean():.3f} dLB {d.mean():+.4f} {se:.4f} (z {d.mean()/se:+.1f}) [{d[h].mean():+.4f},{d[~h].mean():+.4f}] differ {df.mean():.3f} both-on {bo.sum()}: {b[2][bo].mean():.3f} -> {lb[bo].mean():.3f}, {d[bo].mean():+.3f} +- {boot(d[bo],u[bo]):.3f} | only-MD-on {ob.sum()} win {b[2][ob].mean() if ob.sum() else 0:.3f} | only-new-on {(df&~b[1]&on).sum()}")
