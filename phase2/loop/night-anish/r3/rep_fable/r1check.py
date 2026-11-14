import pandas as pd, numpy as np
from collections import Counter, defaultdict
W='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_fable'
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
xp=pd.read_csv(f'{D}/r1in/x_pred.csv'); cat=pd.read_csv(f'{D}/r1in/catalog.csv').set_index('itemID')
fb=pd.read_json(f'{D}/r1in/feedback.jsonl',lines=True,convert_dates=False)
lab=pd.read_csv(f'{D}/r1lab/phase-2-round-1-labels.csv.gz'); ours=pd.read_csv(f'{D}/r1lab/r1_ours_submitted_model_r1sf.csv')
T0=1736380800
print('fb',len(fb),fb.timestamp.min(),fb.timestamp.max(),'slate len',fb.displayed_items.str.len().mean().round(2))
l=lab[lab.timestamp>=T0]
ev=l.groupby('event_id',sort=False).agg(user_id=('user_id','first'),timestamp=('timestamp','first'),slate=('itemID',list)).reset_index()
ev['clicked']=ev.event_id.map(l[l.clicked==1].set_index('event_id').itemID)
for d in (xp,ev): d['k']=d.groupby(['user_id','timestamp']).cumcount()
m=xp.merge(ev,on=['user_id','timestamp','k']).merge(ours.rename(columns={'itemID':'our'}),on='rowid'); print(len(m))
m['day']=(m.timestamp-T0)//86400+1
fu=fb.groupby('user_id').agg(nev=('event_id','size'),nclk=('clicked_item','count'))
m=m.join(fu,on='user_id'); m[['nev','nclk']]=m[['nev','nclk']].fillna(0)
m['seg']=np.where(m.nev==0,'cold',np.where(m.nclk>0,'warm','seen_noclick')); m['hit']=m.clicked==m.our
rng=np.random.default_rng(0)
def boot(df,col,B=500):
    g=df.groupby('user_id')[col].agg(['sum','size']); s=g['sum'].values; n=g['size'].values
    idx=rng.integers(0,len(g),(B,len(g)))
    return 100*s.sum()/n.sum(), (100*s[idx].sum(1)/n[idx].sum(1)).std()
c=m[m.clicked.notna()].copy()
print('R1 overall %.2f ±%.2f'%boot(c,'hit'))
for s,g in c.groupby('seg'): print(s,'users',g.user_id.nunique(),'clicked rows',len(g),'score %.2f ±%.2f'%boot(g,'hit'))
# cold item table r1
g=m[m.seg=='cold']; cc=g[g.clicked.notna()]
on=cc.slate.explode().value_counts(); ck=cc.clicked.value_counts()
gclk=fb.clicked_item.value_counts(); gshow=fb.displayed_items.explode().value_counts()
t=pd.DataFrame({'on_clicked%':100*on/len(cc),'click_share%':100*ck/len(cc)}).fillna(0).sort_values('click_share%',ascending=False).head(6)
t['prior_clicks_rank']=[int(gclk.rank(ascending=False).get(i,-1)) for i in t.index]; t['prior_clicks']=[gclk.get(i,0) for i in t.index]; t['prior_ctr%']=[100*gclk.get(i,0)/gshow.get(i,1) for i in t.index]
t['valid_to_day']=[(cat.valid_to[i]-T0)/86400 for i in t.index]
t.index=t.index.str[-8:]; print('R1 cold items\n',t.round(1)); print('our cold offers',[(i[-8:],n) for i,n in g.our.value_counts().head(3).items()])
top=gclk.index[0]; print('R1 most-prior-clicked item',top[-8:],'by day cold click share',(cc.clicked==top).groupby(cc.day).mean().round(3).values)
# warm rule on r1
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
st=defaultdict(lambda: defaultdict(lambda:[0,0,0]))
for u,t_,s,ci in zip(fb.user_id,fb.timestamp,fb.displayed_items,fb.clicked_item):
    for i in s: st[u][i][1]+=1
    if isinstance(ci,str): e=st[u][ci]; e[0]+=1; e[2]=max(e[2],t_)
def mk(f):
    def rule(u,t):
        best=None;bs=None
        for i,e in st[u].items():
            if e[0]==0 or i not in vf or not (vf[i]<=t<=vt[i]): continue
            s=f(i,e)
            if bs is None or s>bs: bs=s;best=i
        return best
    return rule
w=c[c.seg=='warm'].copy(); w['ours']=w.hit.astype(float)
for name,f in [('mostclicked',lambda i,e:(e[0],e[2]))]+[(f'ctr_shows+{s}',(lambda i,e,s=s:(e[0]/(e[1]+s),e[0],e[2]))) for s in (3,6,8,12)]:
    r=mk(f); it=np.array([r(u,t) for u,t in zip(w.user_id,w.timestamp)],dtype=object)
    on=np.array([i in s for i,s in zip(it,w.slate)]); w['x']=((w.clicked.values==it)&on).astype(float); w['d']=w.x-w.ours
    print('R1 warm %-14s same %5.1f on-slate %5.1f score %.2f diff vs ours %+.2f ±%.2f'%(name,100*np.mean(it==w.our.values),100*on.mean(),100*w.x.mean(),*boot(w,'d')), '| differ&on: rule wins %.1f ours %.1f'%(100*w.x[(it!=w.our.values)&on].mean(),100*w.ours[(it!=w.our.values)&on].mean()))
