from lib import *
j=pd.read_pickle('../../labels_r1/joined.pkl')
for c in ['ours_sf','ours_r1']:
    print(c,'on slate share',np.mean([o in s for o,s in zip(j[c],j.slate)]),'equal',(j.ours_sf==j.ours_r1).mean())
for Td in [2.0,3.0,4.0]:
    d=load(Td); o=d[d.on_slate].copy(); o['nc']=o.nclk.clip(upper=4)
    o['grp']=np.select([o.r1rate>0.75,o.ours_now],['persistent(rivals always offer)','brought by us now'],'other on-slate')
    print('T',Td); print(o.groupby(['grp','nc']).won.agg(['mean','size']).unstack().round(2).to_string())
    b=o[o.grp=='brought by us now']; print(' brought-by-us: size',b['size'].mean().round(2),'r1rate',b.r1rate.mean().round(2),'by lost_to:',b.groupby(b.lost_to.clip(upper=3)).won.agg(['mean','size']).round(2).to_dict('index'))
    p=o[o.grp.str.startswith('pers')]; print(' persistent: size',p['size'].mean().round(2))
