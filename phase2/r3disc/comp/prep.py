import json, pandas as pd, numpy as np, pickle, collections
HU='C:/Users/luka/Documents/Huawei'
def load(r, ours):
    inp=f'{HU}/phase-2-round-{r}-input'
    xp=pd.read_csv(f'{inp}/x_pred.csv'); cat=pd.read_csv(f'{inp}/catalog.csv')
    W=json.load(open(f'{inp}/round_config.json'))['window']
    FB=[json.loads(l) for l in open(f'{inp}/feedback.jsonl',encoding='utf-8')]
    lab=pd.read_csv(f'{HU}/phase-2-round-{r}-labels.csv')
    lab=lab[(lab.timestamp>=W[0])&(lab.timestamp<W[1])]
    g=lab.groupby('event_id',sort=False)
    EV=pd.DataFrame({'user_id':g.user_id.first(),'timestamp':g.timestamp.first(),'items':g.itemID.agg(list)})
    clk=lab[lab.clicked==1].drop_duplicates('event_id').set_index('event_id').itemID
    EV['clicked']=EV.index.map(clk)
    EV=EV.reset_index()
    print(r,'events',len(EV),'dup user-ts',EV.duplicated(['user_id','timestamp']).sum(),'xp dup',xp.duplicated(['user_id','timestamp']).sum())
    o=pd.read_csv(ours).rename(columns={'itemID':'ours'})
    xp=xp.merge(o,on='rowid',how='left')
    M=xp.merge(EV.drop_duplicates(['user_id','timestamp']),on=['user_id','timestamp'],how='left')
    print('rows',len(M),'matched',M.event_id.notna().sum(),'clicked',M.clicked.notna().sum(),'ours on slate',np.mean([o in s for o,s in zip(M.ours,M['items']) if isinstance(s,list)]))
    return dict(xp=M,cat=cat,W=W,FB=FB)
D={2:load(2,f'{HU}/wt_data2/venue_data/round-2/r2_ours_submitted_model_r2ad.csv'),
   1:load(1,f'{HU}/wt_data2/venue_data/round-1/r1_ours_submitted_model_r1sf.csv')}
for r in D:
    FB=D[r]['FB']; ts=np.array([e['timestamp'] for e in FB]); 
    print(r,'FB',len(FB),ts.min(),ts.max(),'W',D[r]['W'],'slate sizes',collections.Counter(len(e['displayed_items']) for e in FB).most_common(8),'noclick',sum(e['clicked_item'] is None for e in FB))
    c=D[r]['cat']; print('cat',len(c),(c.valid_to-c.valid_from).describe().to_dict())
pickle.dump(D,open('base.pkl','wb'))
