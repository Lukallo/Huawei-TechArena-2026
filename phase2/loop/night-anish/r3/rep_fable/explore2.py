import pandas as pd, numpy as np
from collections import Counter, defaultdict
W='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_fable'
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
m=pd.read_pickle(f'{W}/m.pkl'); fb=pd.read_pickle(f'{W}/fb.pkl'); cat=pd.read_csv(f'{D}/r2in/catalog.csv').set_index('itemID')
R1=1736380800
w=m[m.seg=='warm'].copy(); c=w[w.clicked.notna()].copy()
# user history
cl=fb[fb.clicked_item.notna()]
cnt=cl.groupby(['user_id','clicked_item']).agg(n=('event_id','size'),last=('timestamp','max'),n_r1=('timestamp',lambda x:(x>=R1).sum())).reset_index()
hist=defaultdict(dict)
for u,i,n,l,n1 in cnt.itertuples(index=False): hist[u][i]=(n,l,n1)
shown=defaultdict(Counter)
for u,s in zip(fb.user_id,fb.displayed_items): shown[u].update(s)
gpop=cl.clicked_item.value_counts()
# classify clicked item for warm
def cls(u,it,our):
    h=hist[u]
    if it==our: return 'our'
    if it in h:
        return 'prev_clicked_other'
    if it in shown[u]: return 'prev_shown_not_clicked'
    return 'never_shown_to_user'
c['cls']=[cls(u,i,o) for u,i,o in zip(c.user_id,c.clicked,c.our)]
print('warm clicked breakdown %',(100*c.cls.value_counts(normalize=True)).round(1).to_dict())
# is our item the user's most-clicked?
def rank_of(u,it):
    h=hist[u]
    if it not in h: return -1
    return 1+sum(1 for j,v in h.items() if v[0]>h[it][0])
w['our_rank']=[rank_of(u,o) for u,o in zip(w.user_id,w.our)]
c['our_rank']=w.our_rank.loc[c.index]
print('our offer rank among user clicked counts (rows %)',(100*w.our_rank.value_counts(normalize=True)).round(1).head(5).to_dict())
print('hit by our_rank',c.groupby('our_rank').hit.agg(['mean','size']).round(3).head(5).to_dict('index'))
# hit by number of distinct clicked items, total clicks
c['nd']=[len(hist[u]) for u in c.user_id]; c['top_share']=[max(v[0] for v in hist[u].values())/sum(v[0] for v in hist[u].values()) for u in c.user_id]
print(c.groupby(pd.cut(c.nd,[0,1,2,3,5,100])).hit.agg(['mean','size']).round(3))
print(c.groupby(pd.cut(c.nclk,[0,1,2,4,8,16,1000])).hit.agg(['mean','size']).round(3))
print('by day',c.groupby('day').hit.agg(['mean','size']).round(3).to_dict('index'))
# clicked 'never shown': which items? global pop? new in catalog?
ns=c[c.cls=='never_shown_to_user']
print('never_shown clicked: top items share',[(i[-8:],round(v,3)) for i,v in ns.clicked.value_counts(normalize=True).head(6).items()], 'distinct',ns.clicked.nunique())
print('never_shown: clicked item had ANY prior clicks globally %', 100*ns.clicked.isin(gpop.index).mean(), 'valid_from>window start %',100*(cat.valid_from.reindex(ns.clicked).values>1736812800).mean())
po=c[c.cls=='prev_clicked_other']
print('prev_clicked_other: clicked rank dist',pd.Series([rank_of(u,i) for u,i in zip(po.user_id,po.clicked)]).value_counts(normalize=True).round(3).head(4).to_dict())
# was clicked item more recent than ours?
print('prev_clicked_other: clicked last-click more recent than our item %',100*np.mean([hist[u][i][1]>hist[u].get(o,(0,0,0))[1] for u,i,o in zip(po.user_id,po.clicked,po.our)]))
print('prev_clicked_other: clicked n_r1 > our n_r1 %',100*np.mean([hist[u][i][2]>hist[u].get(o,(0,0,0))[2] for u,i,o in zip(po.user_id,po.clicked,po.our)]), ' equal % ',100*np.mean([hist[u][i][2]==hist[u].get(o,(0,0,0))[2] for u,i,o in zip(po.user_id,po.clicked,po.our)]))
# within-round habit: for warm, is r2 click on an item user clicked earlier IN r2?
c=c.sort_values(['user_id','timestamp'])
seen=set(); prev=[]
for u,i in zip(c.user_id,c.clicked):
    prev.append((u,i) in seen); seen.add((u,i))
c['inround_repeat']=prev
print('warm clicks that repeat an earlier in-round click %',100*c.inround_repeat.mean(), ' by cls',c.groupby('cls').inround_repeat.mean().round(3).to_dict())
print('slate size vs hit',c.groupby('n').hit.agg(['mean','size']).round(3).head(7).to_dict('index'))
