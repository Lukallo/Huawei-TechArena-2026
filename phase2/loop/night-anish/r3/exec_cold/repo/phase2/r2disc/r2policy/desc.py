import pandas as pd, numpy as np
pd.set_option('display.width',250)
for Td in [2.0]:
    d=pd.read_pickle(f'cand_T{Td}.pkl')
    d['age_clk']=np.where(d.nclk>0,(d['T']-d.last_clk)/86400,np.nan)
    d['nclk_pre']=d.nclk-d.nclk_r1; d['nshow_pre']=d.nshow-d.nshow_r1
    c=d[d.row_clicked&d.on_slate]
    print('rows clicked',d[d.row_clicked].rowid.nunique(),'on-slate cand rows',len(c))
    def tab(k,dd=c): print(dd.groupby(k).won.agg(['mean','size']).round(3).to_string()); print()
    c=c.assign(nclk_b=c.nclk.clip(upper=5),r1c=c.nclk_r1.clip(upper=3),prec=c.nclk_pre.clip(upper=3),ageb=pd.cut(c.age_clk,[0,0.5,1,2,3,4,6]),skb=c.skip_after.clip(upper=4),nshow_b=c.nshow.clip(upper=8),rr=c.rrank.clip(upper=4),nsr1=c.nshow_r1.clip(upper=5))
    print('by nclk'); tab('nclk_b',c)
    print('by pre clk x r1 clk'); tab(['prec','r1c'],c)
    print('by rrank (0=most recent click)'); tab('rr',c)
    print('age of last click (clicked items)'); tab('ageb',c[c.nclk>0])
    print('skips after last click'); tab('skb',c[c.nclk>0])
    print('never-clicked: by nshow'); tab('nshow_b',c[c.nclk==0])
    print('never-clicked: by nshow_r1'); tab('nsr1',c[c.nclk==0])
    print('nclk==1: by nshow'); tab('nshow_b',c[c.nclk==1])
    print('nclk==1 by r1c x skb'); tab(['r1c','skb'],c[c.nclk==1])
    # on-slate propensity
    a=d[d.row_clicked&(d.nclk>0)]
    print('P(on slate) by rrank', a.groupby(a.rrank.clip(upper=4)).on_slate.mean().round(3).to_dict())
    print('P(on slate) by r1 click', a.groupby(a.nclk_r1.clip(upper=2)).on_slate.mean().round(3).to_dict())
    # number of past clicks on slate vs who wins
    g=c[c.nclk>0].groupby('rowid'); k=g.item.transform('size')
    cc=c[c.nclk>0].assign(k=k.clip(upper=4))
    print('n past clicks on slate -> any wins', cc.groupby('rowid').agg(k=('k','first'),w=('won','max')).groupby('k').w.agg(['mean','size']).round(3).to_string())
    cc['isrec']=cc.rrank==cc.groupby('rowid').rrank.transform('min')
    cc['isfreq']=cc.nclk==cc.groupby('rowid').nclk.transform('max')
    print(cc.groupby(['k','isrec']).won.agg(['mean','size']).round(3).to_string())
    print(cc.groupby(['k','isfreq']).won.agg(['mean','size']).round(3).to_string())
