import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',300)
E=pd.read_parquet('entc2.parquet'); t0=E.t.min(); E['day']=(E.t-t0)//86400
print('ours class dist (all rows):',E[E.ours==1].cls.value_counts(normalize=True).round(3).to_dict())
print('ours by ut:',pd.crosstab(E[E.ours==1].ut,E[E.ours==1].cls))
W=E[(E.ut=='warm')&E.clk].copy()
P1=W[W.cls=='P1'].set_index('row')[['cnt','cp','c1','age','win','inlast','rrank']].add_prefix('p1_')
W=W.join(P1,on='row')
A=W[W.cls!='P1'].copy()
A['ratio']=A.cnt/A.p1_cnt
def tab(df,by,name):
    g=df.groupby(by).agg(n=('win','size'),alt=('win','mean'),p1=('p1_win','mean'),ours=('ours','mean'))
    g['diff']=g.alt-g.p1; g['se']=np.sqrt((g.alt+g.p1-(g.alt-g.p1)**2)/g.n)
    print('---',name); print(g.round(3))
tab(A,'cls','alt class vs P1 on same slate (warm clicked rows)')
PA=A[A.cls.isin(['P2','P3+','PR'])].copy()
PA['tie']=(PA.cnt==PA.p1_cnt)
PA['alt_r1']=np.where(PA.c1>0,'alt_r1','alt_pre'); PA['p1_r1']=np.where(PA.p1_c1>0,'p1_r1','p1_pre')
PA['newer']=PA.age<PA.p1_age
tab(PA,['cls','tie'],'tie')
tab(PA,['alt_r1','p1_r1'],'round of click')
tab(PA,['alt_r1','p1_r1','tie'],'round x tie')
tab(PA,['newer','tie'],'alt more recent than P1')
tab(PA,['inlast'],'alt clicked in user last event')
tab(PA,[pd.cut(PA.ratio,[0,.2,.34,.5,.67,.99,1])],'count ratio')
tab(PA,['c1','p1_c1'],'c1 counts (alt c1, p1 c1)')
tab(PA,['cp','p1_cp'],'cp counts')
tab(PA,['crank'],'crank'); tab(PA,['rrank'],'rrank')
W.to_parquet('warm2.parquet')
