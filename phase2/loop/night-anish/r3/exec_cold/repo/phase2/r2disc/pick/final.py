# final: tiny logistic scorer over past-click candidates, with switch margin delta; LB, on-slate, EST (off-slate = model prob x discount), user-bootstrap SEs vs shipped
exec(open('rules.py').read().split("for Ttr,Tte in")[0])
cols=SETS['tiny']; rng=np.random.default_rng(1); out=[]
for Ttr,Tte in [(2.0,4.0),(3.0,4.0),(4.0,3.0),(4.0,2.0)]:
    d=D[Tte]; s=pd.Series(np.nan,index=d.index)
    for h in [0,1]:
        mdl=fit(Ttr,h,cols); te=(d.half!=h).values; s[te]=mdl.predict(F[Tte].loc[te,cols])
    d=d.assign(p=s); b=pick(d,d.base); bitem=b.item.reindex(d.rowid).values
    for delta in [0.0,0.05,0.10,0.15,0.20]:
        x=pick(d,pd.Series(np.where(d.item.values==bitem,d.p+delta,d.p),index=d.index))
        sw=(x.item!=b.item).values; both=sw&x.on_slate.values&b.on_slate.values
        r=dict(train=Ttr,test=Tte,delta=delta,switch=sw.mean()*100,onslate=x.on_slate.mean()*100,os_score=x.won.sum()/x.on_slate.sum()*100,LB=x.won.mean()*100,h2h_new=x.won[both].mean()*100,h2h_ship=b.won[both].mean()*100,n_h2h=both.sum())
        offx=~x.on_slate.values; offb=~b.on_slate.values
        Bm=sw&offx&~offb; r['breakeven']=b.won[Bm].mean()*100; r['pred_off']=x.p[Bm].mean()*100
        for disc in [1.0,0.75]:
            ex=np.where(offx,x.p*disc,x.won.astype(float)); eb=np.where(offb,b.p*disc,b.won.astype(float))
            df=pd.DataFrame({'u':x.user.values,'e':ex-eb,'l':x.won.values.astype(float)-b.won.values}); gs=df.groupby('u').agg(e=('e','sum'),l=('l','sum'),n=('e','size')).values
            bs=np.array([(lambda v:(v[0]/v[2],v[1]/v[2]))(gs[rng.integers(0,len(gs),len(gs))].sum(0)) for _ in range(300)])
            r[f'dEST@{disc}']=df.e.mean()*100; r[f'se@{disc}']=bs[:,0].std()*100
            if disc==1.0: r['dLB']=df.l.mean()*100; r['seLB']=bs[:,1].std()*100; r['dEST_h0']=df.e[(x.half==0).values].mean()*100; r['dEST_h1']=df.e[(x.half==1).values].mean()*100
        out.append(r)
print(pd.DataFrame(out).round(2).to_string())
