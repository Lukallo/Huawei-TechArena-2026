# hot consensus items vs the user's own pick, rolling state, R1 clicked rows where H is on the slate and user never clicked H
import pandas as pd, numpy as np, collections
pd.set_option('display.width',250)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
cat=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
H=[i for i in vf if i.endswith('b34042') or i.endswith('3e94ad')]
rows=[]
for u,E in ev.items():
    n=collections.Counter(); last={}; nev=0
    for ts,sl,c,r1,rowid,ours in E:
        if r1 and c:
            V=[it for it in n if vf.get(it,9e18)<=ts<vt.get(it,0)]
            F=max(V,key=lambda it:(n[it],last[it])) if V else None
            for h in H:
                if h in sl and n[h]==0:
                    rows.append(dict(h=h[-6:],user=u,day=int((ts-R0)//86400),topn=min(n[F],4) if F else (0 if nev else -1),size=len(sl),H_won=c==h,F_on=F in sl if F else False,F_won=c==F,ours_on=ours in sl,ours_won=c==ours,ours_is_h=ours==h,
                                     n_on=sum(1 for it in V if it in sl)))
        nev+=1
        if c: n[c]+=1; last[c]=ts
d=pd.DataFrame(rows)
for h,x in d.groupby('h'):
    print('\n== hot item',h,'on slate, user never clicked it; clicked rows',len(x),'users',x.user.nunique(),' ours==H share %.2f'%x.ours_is_h.mean())
    g=x.groupby('topn').agg(n=('H_won','size'),users=('user','nunique'),H_win=('H_won','mean'),F_on=('F_on','mean'),F_LB=('F_won','mean'),ours_win=('ours_won','mean'),size=('size','mean'))
    g['F_os']=x[x.F_on].groupby('topn').F_won.mean(); print('topn: -1 brand new, 0 no valid past click, k = top count (rolling history)'); print(g.round(3).to_string())
    print('by slate size:',x.groupby(x['size'].clip(upper=7)).H_won.agg(['size','mean']).round(3).T.to_string())
