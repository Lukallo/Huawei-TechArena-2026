import pandas as pd, numpy as np, collections
pd.set_option('display.width',250)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
AB=('87e0d5','78e6cd'); rows=[]; nb=[]
for u,E in ev.items():
    n=collections.Counter(); shown=collections.Counter(); r1shown=collections.Counter(); newuser=not any(e[3]==0 for e in E); k=0
    for ts,sl,c,r1,rowid,ours in E:
        if r1:
            for it in sl:
                if n[it]==0:
                    rows.append((it[-6:] if it[-6:] in AB else 'other',min(r1shown[it],8),c==it,c is not None,newuser,len(sl),shown[it]-r1shown[it]>0))
            k+=1; r1shown.update(sl)
        shown.update(sl)
        if c: n[c]+=1
d=pd.DataFrame(rows,columns='item r1shows won clicked newuser size preshown'.split())
print('never-clicked items on R1 slates: win rate per SHOW (incl. no-click rows) and per clicked slate, by # prior R1 shows to that user without any click on it')
for name,x in [('always-on A/B, brand-new users',d[(d.item!='other')&d.newuser]),('always-on A/B, users with history',d[(d.item!='other')&~d.newuser]),('other items, never pre-shown',d[(d.item=='other')&~d.preshown])]:
    g=x.groupby('r1shows').agg(n=('won','size'),per_show=('won','mean')); g['per_click']=x[x.clicked].groupby('r1shows').won.mean(); g['click_rate']=x.groupby('r1shows').clicked.mean()
    print(name); print(g.round(3).T.to_string())
