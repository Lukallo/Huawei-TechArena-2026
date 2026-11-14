# Does catalogue metadata (item age at exposure, validity length) predict first-exposure win share? (hit finder without exposure data)
import json, numpy as np, pandas as pd
R0=1736380800
c1=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv'); c2=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-2-input/catalog.csv')
cat=pd.concat([c1,c2]).groupby('itemID').agg(valid_from=('valid_from','min'),valid_to=('valid_to','max'))
print('catalog: valid_from quantiles (days rel R0)',((cat.valid_from-R0)/86400).quantile([0,.1,.25,.5,.75,.9,1]).round(1).tolist())
print('duration days quantiles',((cat.valid_to-cat.valid_from)/86400).quantile([0,.1,.25,.5,.75,.9,1]).round(1).tolist())
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
ev=[json.loads(l) for l in open('C:/Users/luka/Documents/Huawei/phase-2-round-2-input/feedback.jsonl',encoding='utf-8')]
ev.sort(key=lambda e:(e['user_id'],e['timestamp']))
rows=[]; cur=None
for e in ev:
    u=e['user_id']; t=e['timestamp']; c=e.get('clicked_item')
    if u!=cur: cur=u; seen=set(); n=0
    if c:
        for it in e['displayed_items']:
            if it not in seen and it in vf:
                rows.append((it,(t-vf[it])/86400,(vt[it]-vf[it])/86400,(vt[it]-t)/86400,int(it==c),len(e['displayed_items']),int(t>=R0),n))
    seen.update(e['displayed_items']); n+=1
d=pd.DataFrame(rows,columns=['it','age','dur','left','won','size','inr','nprev'])
d['lift']=d.won-1/d['size']
pd.set_option('display.width',200)
for nm,x in (('pre-round',d[d.inr==0]),('round-1 pooled, user has history',d[(d.inr==1)&(d.nprev>0)])):
    print(nm,len(x),'first exposures; base win',round(x.won.mean(),3))
    for col,b in (('age',[-1,1,2,4,8,16,1000]),('dur',[0,3,6,10,20,1000]),('left',[0,1,2,4,8,1000])):
        g=x.groupby(pd.cut(x[col],b),observed=False); print(col,pd.DataFrame({'n':g.size(),'items':g.it.nunique(),'win%':(100*g.won.mean()).round(1),'lift_vs_1/size%':(100*g.lift.mean()).round(1)}).T.to_string())
# item-level: is first-exposure win share stable across pre-round vs round-1?  and concentration
a=d[d.inr==0].groupby('it').won.agg(['sum','size']); b=d[(d.inr==1)&(d.nprev>0)].groupby('it').won.agg(['sum','size'])
j=a.join(b,lsuffix='_pre',rsuffix='_r1',how='inner'); j=j[(j.size_pre>=20)&(j.size_r1>=20)]
print('items with >=20 first exposures in both periods:',len(j),'corr of win share',round(np.corrcoef(j.sum_pre/j.size_pre,j.sum_r1/j.size_r1)[0,1],3))
# split-half reliability of round-1 first-exposure win share (is 'quality' a real item property?)
x=d[(d.inr==1)&(d.nprev>0)].copy(); x['h']=np.random.default_rng(0).integers(0,2,len(x))
p=x.groupby(['it','h']).won.agg(['mean','size']).unstack(); p=p[(p['size'][0]>=15)&(p['size'][1]>=15)]
print('round-1 split-half: items',len(p),'corr',round(np.corrcoef(p['mean'][0],p['mean'][1])[0,1],3))
print('round-1 first-exposure coverage: items with >=1 first exposure',x.it.nunique(),'; >=30:',(x.groupby('it').size()>=30).sum(),'of catalogue',len(cat))
