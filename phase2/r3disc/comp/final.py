# combined exact tally on realised round 2: proposed = ctr(1,14) on warm rows + most-clicked-last-round hit for new users + our realised offer elsewhere
import pandas as pd, numpy as np, pickle, collections
from m1 import boot, half
D=pickle.load(open('base.pkl','rb')); d=D[2]; cat=d['cat']; CV=dict(zip(cat.itemID,zip(cat.valid_from,cat.valid_to)))
C=pd.read_parquet('cand2.parquet'); C=C[C.clk]
rows=C.groupby('row').agg(uid=('uid','first'),t=('t','first'),warm=('crank','max'),known=('u_ev','max')).reset_index()
rows['ut']=np.where(rows.warm>0,'warm',np.where(rows.known>0,'cold','new'))
rows=rows.merge(C[C.ours==1][['row','win']].rename(columns={'win':'ours'}),on='row',how='left')
P=C[C.c>0].copy()
def pk(f,nm):
    P['_s']=f(P); i=P.sort_values(['_s','c','age_c'],ascending=[False,False,True]).groupby('row').head(1)
    return i.assign(**{nm:i.win*i.on,nm+'_on':i.on})[['row',nm,nm+'_on']]
for nm,f in [('m2',lambda P:P.c*1e6-P.age_c),('ctr14',lambda P:(P.c+1)/(P.s+14)),('ctr10',lambda P:(P.c+1)/(P.s+10)),('ctr2_20',lambda P:(P.c+2)/(P.s+20))]:
    rows=rows.merge(pk(f,nm),on='row',how='left')
ck=collections.Counter(e['clicked_item'] for e in d['FB'] if e['timestamp']>=1736380800 and e['clicked_item'])
rank=[i for i,_ in ck.most_common(50)]
on=C[C.on==1].groupby('row').item.agg(set); win=C[C.win==1].set_index('row').item
h=[]; 
for r,t in zip(rows.row,rows.t):
    it=next(i for i in rank if CV[i][0]<=t<CV[i][1]); h.append((int(it in on[r]),int(it==win[r])))
h=np.array(h); rows['hit_on']=h[:,0]; rows['hit']=h[:,1]
for k in ['m2','ctr14','ctr10','ctr2_20']:
    rows[k]=rows[k].fillna(rows.ours); rows[k+'+hit']=np.where(rows.ut=='new',rows.hit,rows[k])
rows['day']=(rows.t-d['W'][0])//86400; rows['h']=rows.uid.map(half)
cols=['ours','m2','ctr14','ctr10','ctr2_20','m2+hit','ctr14+hit','ctr10+hit','ctr2_20+hit']
se,sed=boot(rows,cols,B=300)
print('REALISED ROUND 2, all clicked rows',len(rows),'(exact on-slate; off-slate picks counted as losses = lower bound)')
for c,s,sd in zip(cols,se,sed):
    print(f'  {c:12s} {100*rows[c].mean():6.2f} ±{100*s:.2f}  vs ours {100*(rows[c].mean()-rows.ours.mean()):+.2f} ±{100*sd:.2f} | half0 {100*(rows[rows.h==0][c].mean()-rows[rows.h==0].ours.mean()):+.2f} half1 {100*(rows[rows.h==1][c].mean()-rows[rows.h==1].ours.mean()):+.2f}')
print('on-slate share of picks: ctr14 %.4f ctr10 %.4f hit(new rows) %.4f'%(rows.ctr14_on.mean(),rows.ctr10_on.mean(),rows[rows.ut=='new'].hit_on.mean()))
print('by day (ours, m2, ctr14+hit):'); print((100*rows.groupby('day')[['ours','m2','ctr14','ctr14+hit']].mean()).round(2).to_string())
print('by user type:'); print((100*rows.groupby('ut')[['ours','m2','ctr14','ctr14+hit']].mean()).round(2).assign(n=rows.groupby('ut').size()).to_string())
