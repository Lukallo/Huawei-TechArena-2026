import pandas as pd, numpy as np, collections, json
I2='C:/Users/luka/Documents/Huawei/phase-2-round-2-input/'
cat=pd.read_csv(I2+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
H=[[i for i in vf if i.endswith(s)][0] for s in ('3e94ad','b34042')]
print('H ids',H,[(vf[h],vt[h]) for h in H])
n=collections.defaultdict(collections.Counter); shown=collections.defaultdict(set); seen=set()
for l in open(I2+'feedback.jsonl'):
    e=json.loads(l); u=e['user_id']; seen.add(u); shown[u]|=set(e['displayed_items'])
    if e['clicked_item']: n[u][e['clicked_item']]+=1
xp=pd.read_csv(I2+'x_pred.csv'); seg=[];hh=[]
for u,ts in zip(xp.user_id,xp.timestamp):
    if u not in seen: s='brand new'
    else:
        v=[k for it,k in n[u].items() if vf.get(it,9e18)<=ts<vt.get(it,0)]
        s='no valid past click' if not v else ('top1' if max(v)==1 else ('top2' if max(v)==2 else 'top3+'))
    seg.append(s); c=[h[-6:] for h in H if h not in shown[u] and vf[h]<=ts<vt[h]]; hh.append(c[0] if c else 'none')
xp['seg']=seg; xp['H']=hh
print((pd.crosstab(xp.seg,xp.H,normalize='all')*100).round(2).to_string())
print('users never shown:',{h[-6:]:sum(1 for u in xp.user_id.unique() if h not in shown[u]) for h in H})
D=pd.read_pickle('rows.pkl'); d=D[(D['T']==4.0)&D.clicked&(D.nV>1)]
print('T=4 FR_same share %.3f'%d.FR_same.mean()); m=d.F_on&d.F2_on&d.R_on&~d.FR_same
print('F,F2,R all on slate, R!=F: n',m.sum(),'F %.3f F2 %.3f R %.3f'%(d.F_won[m].mean(),d.F2_won[m].mean(),d.R_won[m].mean()))
print('n_on mean T=4 %.2f ; T=0 %.2f'%(D[(D['T']==4.0)].n_on.mean(),D[(D['T']==0.0)].n_on.mean()))
