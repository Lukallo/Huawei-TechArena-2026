# decomposes LR-vs-shipped switches; natural experiment for off-slate picks = LR picks that are NOT persistent on the user's history slates but happen to be on the test slate
exec(open('rules.py').read().split("for Ttr,Tte in")[0])
cols=SETS['pref']
for Ttr,Tte in [(3.0,4.0),(2.0,4.0),(4.0,2.0),(4.0,3.0)]:
    d=D[Tte]; s=pd.Series(np.nan,index=d.index)
    for h in [0,1]:
        mdl=fit(Ttr,h,cols); te=(d.half!=h).values; s[te]=mdl.predict(F[Tte].loc[te,cols])
    d=d.assign(p=s,pers=d.r1rate>0.75)
    b=pick(d,d.base); n=len(b); print(f'=== train {Ttr} -> test {Tte}; rows {n}; shipped LB {b.won.mean()*100:.2f}')
    for delta in [0.0,0.05,0.10,0.20]:
        # switch only if LR prob of best alt exceeds LR prob of shipped pick by delta
        pb=b.p.reindex(d.rowid).values; sc=np.where(d.item.values==b.item.reindex(d.rowid).values,d.p+delta,d.p)
        x=pick(d,pd.Series(sc,index=d.index)); sw=(x.item!=b.item)
        A=sw&x.on_slate&b.on_slate; B=sw&~x.on_slate&b.on_slate; C=sw&x.on_slate&~b.on_slate; Dd=sw&~x.on_slate&~b.on_slate
        # natural experiment: switched pick is non-persistent yet on slate
        NE=sw&x.on_slate&~x.pers
        f=lambda m,y: f'{y[m].mean()*100:5.1f}' if m.sum() else '  nan'
        est_off=x.won[NE].mean() if NE.sum() else np.nan     # empirical win rate of non-persistent switched picks when on slate
        est=(x.won.sum()+est_off*(B.sum()+Dd.sum()))/n*100; est_cal=(x.won.sum()+x.p[B|Dd].sum())/n*100
        print(f' delta {delta:.2f}: switch {sw.mean()*100:4.1f}% | A both-on n={A.sum()} new {f(A,x.won)} base {f(A,b.won)} | B new-off/base-on n={B.sum()} base wins {f(B,b.won)} (break-even), LR-pred new {f(B,x.p)} | C new-on/base-off n={C.sum()} new {f(C,x.won)} | D both-off n={Dd.sum()} | NE n={NE.sum()} new {f(NE,x.won)} pred {f(NE,x.p)} base-on-same-rows {f(NE,b.won)} | LB {x.won.mean()*100:.2f} EST(NE rate) {est:.2f} EST(LR-pred) {est_cal:.2f}')
