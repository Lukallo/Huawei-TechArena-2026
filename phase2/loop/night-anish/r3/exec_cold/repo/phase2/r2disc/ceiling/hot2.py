import pandas as pd, numpy as np, collections
pd.set_option('display.width',250)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
cat=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
H=[i for i in vf if i.endswith('b34042') or i.endswith('3e94ad')]
rows=[]; cold=[]; preshow=collections.Counter(); prewin=collections.Counter()
for u,E in ev.items():
    n=collections.Counter(); last={}; nev=0; shown=collections.Counter(); newuser=not any(e[3]==0 for e in E)
    for ts,sl,c,r1,rowid,ours in E:
        if not r1:
            for it in sl: preshow[it]+=1
            if c: prewin[c]+=1
        if r1 and c:
            V=[it for it in n if vf.get(it,9e18)<=ts<vt.get(it,0)]
            F=max(V,key=lambda it:(n[it],last[it])) if V else None
            for h in H:
                if h in sl and n[h]==0:
                    rows.append(dict(h=h[-6:],user=u,topn=min(n[F],4) if F else 0,size=min(len(sl),7),pshow=min(shown[h],3),H_won=c==h,F_won=c==F,ours_won=c==ours,nonpast=len(sl)-sum(1 for it in V if it in sl)))
            if newuser: cold.append(dict(user=u,day=int((ts-R0)//86400),size=len(sl),click=c[-6:],ours=ours[-6:],ours_won=c==ours,first=c not in n))
        nev+=1; shown.update(sl)
        if c: n[c]+=1; last[c]=ts
d=pd.DataFrame(rows)
print('H on slate & never clicked by user: H win vs ours vs F(LB), by prior shows of H to the user'); print(d.groupby(['h','pshow']).agg(n=('H_won','size'),H=('H_won','mean'),ours=('ours_won','mean'),F=('F_won','mean')).round(3).to_string())
print('by slate size (first exposure only, pshow==0)'); print(d[d.pshow==0].groupby(['h','size']).agg(n=('H_won','size'),H=('H_won','mean'),ours=('ours_won','mean'),F=('F_won','mean')).round(3).to_string())
print('first exposure, by topn'); print(d[d.pshow==0].groupby(['h','topn']).agg(n=('H_won','size'),H=('H_won','mean'),ours=('ours_won','mean'),F=('F_won','mean')).round(3).to_string())
c=pd.DataFrame(cold); print('\nbrand-new users (no pre-round events) clicked rows',len(c),'mean size %.2f'%c['size'].mean(),' ours wins %.3f'%c.ours_won.mean(),' size dist',c['size'].value_counts().sort_index().to_dict())
print('their winners (top 8 share):',(c.click.value_counts(normalize=True).head(8)*100).round(1).to_dict())
print('our lane-A picks for them (top 5 share):',(c.ours.value_counts(normalize=True).head(5)*100).round(1).to_dict())
print('ours win by day',c.groupby('day').ours_won.mean().round(3).to_dict(),' winner is an item the user never clicked before (in-round) by day',c.groupby('day')['first'].mean().round(3).to_dict())
# pre-round CTR of hot items (size-3 logged slates)
pr=pd.DataFrame({'show':preshow,'win':prewin}).fillna(0); pr['ctr']=pr.win/pr.show; pr=pr[pr.show>=30]; pr['rank']=pr.ctr.rank(ascending=False)
print('\npre-round items with >=30 shows:',len(pr),'; ctr quantiles',pr.ctr.quantile([.5,.9,.99]).round(3).to_dict())
for h in H+[i for i in vf if i[-6:] in ('87e0d5','78e6cd','a6caf9','ab280a')]: print(h[-6:],pr.loc[h].round(3).to_dict() if h in pr.index else ('not in pre-round (>=30 shows)',preshow.get(h,0),prewin.get(h,0)))
