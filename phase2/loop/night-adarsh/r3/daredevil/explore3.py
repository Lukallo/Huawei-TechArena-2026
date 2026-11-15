import pandas as pd, numpy as np, collections
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'
ev=pd.read_pickle(H+'ev.pkl'); R0=1736380800; DAY=86400
d=pd.read_pickle('cold_long.pkl')
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',100)
# warm users: first-exposure CTR per item in round 1 (item never seen by user before, incl pre-round), and by user's r1 row idx
fs=collections.Counter(); fc=collections.Counter(); fsk=collections.Counter(); fck=collections.Counter()
for u,E in ev.items():
    if all(e[3] for e in E): continue
    seen=set(); k=0
    for e in E:
        if e[3]:
            for it in e[1]:
                if it not in seen:
                    fs[it]+=1; fc[it]+=(e[2]==it); fsk[k//3]+=1; fck[k//3]+=(e[2]==it)
            k+=1
        seen.update(e[1])
print('warm users: first-exposure CTR of never-seen items by r1 row idx//3:', {k:(fsk[k], round(fck[k]/fsk[k],3)) for k in sorted(fsk)})
# cold: per item first-exposure k distribution
g=d[d.nexp==0].groupby('item').agg(n=('y','size'),ctr=('y','mean'),kmean=('k','mean'),kmin=('k','min'),kmax=('k','max'))
g['warm_n']=[fs[i] for i in g.index]; g['warm_fe']=[fc[i]/max(fs[i],1) for i in g.index]
g=g.sort_values('kmean'); g.index=[str(i)[:7] for i in g.index]
print(g.round(3).to_string())
# the two hits by k
hits=d[d['rank']<2].groupby(['rank','k']).y.mean().unstack(0); print(hits.round(3).T.to_string())
# hit click prob at k by whether user clicked that hit before / clicked other hit before / nothing
dd=d[d['rank']<2].copy()
tot=dd.groupby(['u','k']).nclk.transform('sum'); dd['state']=np.where(dd.nclk>0,'clicked_this',np.where(tot>0,'clicked_other_hit','neither'))
print(dd.groupby(['state',dd.k.clip(upper=14)//3]).y.agg(['size','mean']).round(3).unstack(1).to_string())
# share of users in each state by k
# r2 input: cold share
import json
x=pd.read_parquet('C:/ta/data/r2in/x_pred.parquet'); print(x.columns.tolist(), len(x))
fu=set()
with open('C:/ta/data/r2in/feedback.jsonl') as f:
    for line in f: fu.add(json.loads(line)['user_id'])
print('r2 x_pred users',x.user_id.nunique(),'not in feedback',(~x.user_id.drop_duplicates().isin(fu)).sum(),'rows share',(~x.user_id.isin(fu)).mean())
