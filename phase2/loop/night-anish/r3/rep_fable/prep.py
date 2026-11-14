import pandas as pd, numpy as np, json
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
W='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_fable'
xp=pd.read_csv(f'{D}/r2in/x_pred.csv')
fb=pd.read_json(f'{D}/r2in/feedback.jsonl',lines=True,convert_dates=False)
lab=pd.read_csv(f'{D}/r2lab/phase-2-round-2-labels.csv.gz')
ours=pd.read_csv(f'{D}/r2_ours_submitted_model_r2riv.csv')
t0=xp.timestamp.min()
print('r1win',json.load(open(f'{D}/r1in/round_config.json'))['window'], 'fb ts',fb.timestamp.min(),fb.timestamp.max())
l2=lab[lab.timestamp>=t0]
ev=l2.groupby('event_id',sort=False).agg(user_id=('user_id','first'),timestamp=('timestamp','first'),slate=('itemID',list)).reset_index()
ck=l2[l2.clicked==1].set_index('event_id').itemID
ev['clicked']=ev.event_id.map(ck)
# handle dup key by rank within key
for d in (xp,ev):
    d['k']=d.groupby(['user_id','timestamp']).cumcount()
m=xp.merge(ev,on=['user_id','timestamp','k']).merge(ours.rename(columns={'itemID':'our'}),on='rowid')
assert len(m)==75000
m['day']=(m.timestamp-1736812800)//86400+1
m['our_on']=[o in s for o,s in zip(m.our,m.slate)]
print('our item on slate share',m.our_on.mean())
fu=fb.groupby('user_id').agg(nev=('event_id','size'),nclk=('clicked_item','count'))
m=m.join(fu,on='user_id'); m[['nev','nclk']]=m[['nev','nclk']].fillna(0)
m['seg']=np.where(m.nev==0,'cold',np.where(m.nclk>0,'warm','seen_noclick'))
m['hit']=(m.clicked==m.our)
m['n']=m.slate.str.len()
m.to_pickle(f'{W}/m.pkl'); fb.to_pickle(f'{W}/fb.pkl')
c=m[m.clicked.notna()]
rng=np.random.default_rng(0)
def boot(c,col='hit',B=1000):
    g=c.groupby('user_id')[col].agg(['sum','size']); s=g['sum'].values; n=g['size'].values
    idx=rng.integers(0,len(g),(B,len(g)))
    return 100*s.sum()/n.sum(), (100*s[idx].sum(1)/n[idx].sum(1)).std()
print('ALL rows',len(m),'clicked',len(c),'score %.2f se %.2f'%boot(c))
for sname,g in m.groupby('seg'):
    cc=g[g.clicked.notna()]
    print(sname,'users',g.user_id.nunique(),'rows',len(g),'clicked',len(cc),'ctr %.3f'%(len(cc)/len(g)),'score %.2f se %.2f'%boot(cc),'our_on %.3f'%g.our_on.mean(),'top our item share %.3f'%g.our.value_counts(normalize=True).iloc[0], g.our.value_counts().index[0][-8:], 'slate n %.2f'%g.n.mean())
print(m.groupby('day').size().to_dict())
print(m.groupby(['day','seg']).size().unstack().to_dict())
