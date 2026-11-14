# Diagnostic (user-fold cross-fit, not time split): does item appeal drive choice equally at all user ranks?
import pandas as pd, numpy as np, json
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
ev=pd.DataFrame([json.loads(l) for l in open(D+'feedback.jsonl')]).sort_values(['timestamp','event_id']).reset_index(drop=True)
ev['rk']=ev.groupby('user_id').cumcount(); ev['clk']=ev.clicked_item.apply(lambda c:isinstance(c,str))
ev['day']=(ev.timestamp-ev.timestamp.min())//86400
rng=np.random.default_rng(0); us=ev.user_id.unique(); fold=dict(zip(us,rng.integers(0,5,len(us)))); ev['f']=ev.user_id.map(fold)
base=ev.groupby('rk').clk.mean()/3
L=ev.explode('displayed_items').rename(columns={'displayed_items':'itemID'}); L['c']=(L.itemID==L.clicked_item).astype(int); L['e']=L.rk.map(base)
L['reg']=np.where(L.rk<=5,'lo',np.where(L.rk>=10,'hi','mid'))
out=[]
for f in range(5):
    trn=L[L.f!=f]; tst=L[(L.f==f)&L.clk].copy()
    for name,sub in [('all',trn),('lo',trn[trn.reg=='lo']),('hi',trn[trn.reg=='hi'])]:
        g=sub.groupby('itemID').agg(c=('c','sum'),e=('e','sum'))
        k=10*g.c.sum()/g.e.sum()*0+1.0  # prior strength in expected-click units
        s=((g.c+1.0)/(g.e+1.0))
        tst['s_'+name]=tst.itemID.map(s).fillna(1.0)+1e-9*rng.random(len(tst))
    out.append(tst)
T=pd.concat(out); T=T[T.groupby('event_id').c.transform('size')==3]
res=[]
for name in ['all','lo','hi']:
    T['top']=T['s_'+name]==T.groupby('event_id')['s_'+name].transform('max')
    h=T[T.top].set_index('event_id').c; res.append(h.rename(name))
R=pd.concat(res,axis=1).join(ev.set_index('event_id')[['rk','user_id','day']])
R['rb']=pd.cut(R.rk,[-1,1,3,5,9,13,19])
print(R.groupby('rb')[['all','lo','hi']].agg('mean').round(3).assign(n=R.groupby('rb').size()))
print(R.groupby('day')[['all','lo','hi']].mean().round(3))
# SE per bin ~ sqrt(.25/n)
print('se approx',(0.5/np.sqrt(R.groupby('rb').size())).round(3).values)
# lift reliability: lo vs hi halves
L['h']=L.user_id.map(fold)%2
g=L[L.reg!='mid'].groupby(['itemID','reg','h']).agg(c=('c','sum'),e=('e','sum')); g=g[g.e>0]; g['l']=np.log((g.c+.5)/(g.e+.5)); w=g.l.unstack(['reg','h']).dropna()
print('log-lift corr (reg,userhalf)',len(w)); print(w.corr().round(3)); print('clicks per cell',g.c.groupby(['reg','h']).sum())
