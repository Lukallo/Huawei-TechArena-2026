import pandas as pd, numpy as np, lightgbm as lgb
from feat2 import FEATS
from m1 import half, fit, evaluate, boot
pd.set_option('display.width',250); pd.set_option('display.max_rows',100)
C=pd.read_parquet('cand2.parquet'); C['h']=C.uid.map(half)
m=lgb.Booster(model_file='m_r2h0.txt')
T=C[(C.h==1)&C.clk].copy(); T['sc']=m.predict(T[FEATS])
T['cls']=np.select([T.crank==1,T.crank==2,T.crank>2,T.s>0],['P1','P2','P3+','SH'],'NS')
T['warm']=T.groupby('row').crank.transform('max')>0
i=T.groupby('row').sc.idxmax(); P=T.loc[i]
m2=T[T.crank==1].set_index('row').win.rename('m2w'); P=P.join(m2,on='row')
print('model argmax-all picks by class (test half, clicked rows):')
print(P.groupby(['warm','cls']).agg(n=('win','size'),on=('on','mean'),win_on=('win',lambda s:np.nan),).assign(
  win_on=P[P.on==1].groupby(['warm','cls']).win.mean(), m2_on=P[P.on==1].groupby(['warm','cls']).m2w.mean(), n_on=P[P.on==1].groupby(['warm','cls']).size()).round(3))
# which NS items get picked
ns=P[P.cls.isin(['NS','SH'])]; vc=ns.item.value_counts().head(8)
for it in vc.index:
    x=ns[ns.item==it]; print(it[-6:],'picked',len(x),'on',x.on.mean().round(3),'win|on',x[x.on==1].win.mean().round(3),'m2|on',x[x.on==1].m2w.mean().round(3),'g_ctr_r',x.g_ctr_r.iloc[0].round(3),'g_s_r',x.g_s_r.iloc[0],'left0',x.left.max().round(2))
# general: on-slate items, win rate by class x on-slate status of score rank
# calibration of the selection effect: for past-click picks (differ from m2), compare features on vs off slate
pp=P[(P.cls.isin(['P2','P3+']))]
print(pp.groupby('on')[['c','c_r','c_o','s','g_ctr_r','crank','npc','cshare','sc']].mean().round(3))
