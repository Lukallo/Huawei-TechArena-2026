import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
E=pd.read_parquet('entc2.parquet'); t0=E.t.min(); E['day']=(E.t-t0)//86400
N=E[E.cls.isin(['NS','SH'])]
vc=N.item.value_counts(); code={it:f'H{i+1}' for i,it in enumerate(vc.index[:14])}
E['code']=E.item.map(code)
# global stats of top hits
G=E[E.code.notna()].groupby('code').agg(gclk=('gclk','first'),gsh=('gsh','first'),gclk1=('gclk1','first'),gsh1=('gsh1','first'),vf=('vf','first'),vt=('vt','first'),n=('row','size'),tmin=('t','min'),tmax=('t','max'))
G['ctr']=G.gclk/G.gsh; G['ctr1']=G.gclk1/G.gsh1; G[['vf','vt','tmin','tmax']]=((G[['vf','vt','tmin','tmax']]-t0)/86400).round(2)
# global rank by clicks among catalog valid
allg=E.drop_duplicates('item').set_index('item')
print(G.sort_values('n',ascending=False).round(3))
C=E[E.clk]
for ut in ['new','cold','warm']:
    X=E[(E.ut==ut)&E.code.notna()]; nr=E[E.ut==ut].groupby('day').row.nunique()
    print('---',ut,'presence by day'); print((pd.crosstab(X.code,X.day)/nr).round(3))
    Xc=C[(C.ut==ut)&C.code.notna()]
    print(' win rate when present (clicked slates):',Xc.groupby('code').win.agg(['mean','size']).round(3).T.to_dict())
# new-user slate patterns
X=E[E.ut=='new'].assign(code=lambda x:x.code.fillna('oth'))
pat=X.groupby('row').code.agg(lambda s:'+'.join(sorted(s)))
d=X.drop_duplicates('row').set_index('row').day
print(pd.crosstab(pat,d).assign(tot=lambda x:x.sum(1)).sort_values('tot',ascending=False).head(25))
# how user-specific are the hit sets? same user same day -> same set?
X2=pd.DataFrame({'pat':pat,'day':d,'uid':X.drop_duplicates('row').set_index('row').uid})
print('new users: distinct patterns per user-day mean',X2.groupby(['uid','day']).pat.nunique().mean())
