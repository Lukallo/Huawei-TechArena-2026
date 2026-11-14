# who brings non-persistent past clicks onto the slate, and is the LR calibrated there?  + tiny model coefficients in raw units
exec(open('rules.py').read().split("for Ttr,Tte in")[0])
for name in ['pref','tiny']:
    cols=SETS[name]; print('#### feature set',name)
    for Ttr,Tte in [(3.0,4.0),(4.0,2.0),(4.0,3.0)]:
        d=D[Tte]; s=pd.Series(np.nan,index=d.index)
        for h in [0,1]:
            mdl=fit(Ttr,h,cols); te=(d.half!=h).values; s[te]=mdl.predict(F[Tte].loc[te,cols])
        d=d.assign(p=s,pers=d.r1rate>0.75)
        o=d[d.on_slate]
        o=o.assign(grp=np.select([o.pers,o.ours_now&(o.rival_r1<0.25),o.nshow_r1==0],['persistent','we brought it (rivals rarely)','never on R1 slate before T'],'sporadic rival'),pb=pd.cut(o.p,[0,.2,.4,.6,1]))
        print(f'train {Ttr} test {Tte}: calibration of P(win|on slate) by who brought the candidate (actual / predicted / n)')
        print(o.groupby('grp').agg(actual=('won','mean'),pred=('p','mean'),n=('won','size')).round(3).T.to_string())
        q=o[o.grp!='persistent']; print(' non-persistent by pred bin:',q.groupby('pb').agg(actual=('won','mean'),pred=('p','mean'),n=('won','size')).round(2).to_dict('index'))
        q=o[o.grp.str.startswith('we')]; print(' we-brought by pred bin:',q.groupby('pb').agg(actual=('won','mean'),pred=('p','mean'),n=('won','size')).round(2).to_dict('index'))
# raw-unit tiny model on all on-slate candidates pooled over T
X=pd.concat([F[T].loc[D[T].on_slate,SETS['tiny']] for T in D]); y=pd.concat([D[T].won[D[T].on_slate] for T in D]).astype(int)
m=LR().fit(X,y); raw=m.coef_/m.sd; b0=m.w[0]-(raw*m.mu).sum()
print('tiny raw coefs:',dict(zip(SETS['tiny'],raw.round(3))),'intercept',round(b0,3))
