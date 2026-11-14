import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
R0=1736380800
x=pd.read_pickle('entries.pkl'); x=x[x.r1==1].copy(); x['day']=(x.ts-R0)//86400; x['sh']=x.item.str[4:10]
s=x.groupby(['u','ts']).agg(nopre=('nopre','first'),k=('k','first'),day=('day','first'),size=('won','size'),clicked=('clicked','first')).reset_index()
print('click rate by day: warm',s[~s.nopre].groupby('day').clicked.mean().round(3).to_dict(),' nopre',s[s.nopre].groupby('day').clicked.mean().round(3).to_dict())
print('warm click rate by k',s[~s.nopre].groupby('k').clicked.mean().round(2).to_dict())
print('nopre size-2 slates click rate by k',s[s.nopre&(s['size']==2)].groupby(pd.cut(s.k,[0,1,2,3,5,8,15])).clicked.agg(['mean','size']).round(3).to_dict())
n=x[x.nopre]
third=n[~n.sh.isin(['034de9','26ec35'])]
print('third items (ps=0) by k: ctr, wr'); print(third.groupby(pd.cut(third.k,[0,2,4,6,8,10,12,15])).agg(n=('won','size'),ctr=('won','mean'),items=('item','nunique'),ps=('pshow','mean')).round(3).T.to_string())
print('third wr by k', third[third.clicked].groupby(pd.cut(third[third.clicked].k,[0,2,4,6,8,10,12,15])).won.mean().round(3).to_dict())
e=n[n.sh=='ec1704']; print('ec1704 nopre by k',e.groupby(pd.cut(e.k,[0,6,8,10,12,15])).agg(n=('won','size'),ctr=('won','mean'),c=('clicked','sum'),w=('won','sum')).T.to_string()); print('ec1704 nopre by day',e.groupby('day').agg(n=('won','size'),c=('clicked','sum'),w=('won','sum')).T.to_string())
# consensus items on slates of nopre users at same k as third items, for comparison
cons=n[n.sh.isin(['034de9','26ec35'])]
print('consensus ctr by k',cons.groupby(pd.cut(cons.k,[0,2,4,6,8,10,12,15])).won.mean().round(3).to_dict())
# after the third-item was clicked by nopre user: next rows? (does not reappear) skip
# ec1704 among warm users: by pshow/pclk
w=x[(~x.nopre)&(x.sh=='ec1704')]
print('ec1704 warm users',w.u.nunique(),'entries',len(w)); w['ps']=np.minimum(w.pshow,8); w['pc']=np.minimum(w.pclk,3)
t=w.groupby(['pc','ps']).agg(n=('won','size'),ctr=('won','mean'),c=('clicked','sum'),wins=('won','sum')); t['wr']=t.wins/t.c; print(t.round(3).T.to_string())
print('ec1704 warm by day',w.groupby('day').agg(n=('won','size'),c=('clicked','sum'),w=('won','sum')).assign(wr=lambda d:d.w/d.c).round(3).T.to_string())
print('ec1704 warm, pc=0: wr by slate size',w[(w.pclk==0)&w.clicked].groupby('size').won.agg(['mean','size']).round(3).T.to_string())
# was ec1704 ever in pre-round clicked by these warm users? (pclk counts pre-round too)
# users seeing ec1704 many times
cnt=w.groupby('u').size(); print('exposures per warm user',cnt.describe().round(1).to_dict())
# other globally strong items among warm, non-past-click (pc=0) entries on clicked slates, R1
a=x[(x.pclk==0)&x.clicked].groupby('sh').agg(app_c=('won','size'),wins=('won','sum'),users=('u','nunique'),size=('size','mean'),ps=('pshow','mean'))
a['wr']=a.wins/a.app_c; a['wr_s']=(a.wins+5)/(a.app_c+50)
print('R1 all users pc=0 entries on clicked slates: top by shrunk wr'); print(a.sort_values('wr_s',ascending=False).head(15).round(3).to_string())
print('wr distribution items app_c>=100',a[a.app_c>=100].wr.describe().round(3).to_dict())
