import json, collections, numpy as np, pandas as pd
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
O='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_h1'
R1=1736380800
x=pd.read_pickle(f'{O}/rows.pkl'); x=x[x.event_id.notna()].reset_index(drop=True)
# shows split pre-round vs round-1 pooled slates; clicks split too
s_pre=collections.defaultdict(collections.Counter); s_r1=collections.defaultdict(collections.Counter)
c_pre=collections.defaultdict(collections.Counter); c_r1=collections.defaultdict(collections.Counter)
for line in open(f'{D}/r2in/feedback.jsonl'):
    e=json.loads(line); u=e['user_id']; r1=e['timestamp']>=R1
    S=s_r1 if r1 else s_pre; C=c_r1 if r1 else c_pre
    for it in set(e['displayed_items']): S[u][it]+=1
    if e['clicked_item']: C[u][e['clicked_item']]+=1
def pick(L,k): return max(L,key=lambda t:(t[1]/(t[2]+k),t[1],t[3]))[0]
def mode(L): return max(L,key=lambda t:(t[1],t[3]))[0]
m=x.clicked.notna().values; warm=x.cands.map(len).values>0
h1=np.array([pick(L,6) if L else o for L,o in zip(x.cands,x.ours)],object); o=x.ours.values
md=np.array([mode(L) if L else o for L,o in zip(x.cands,x.ours)],object)
diff=warm&(h1!=o)
# where does fav's no-click exposure come from
fr=[]; 
for i in np.where(diff&m)[0]:
    u=x.user_id[i]; f=md[i]
    fr.append((s_pre[u][f]-c_pre[u][f], s_r1[u][f]-c_r1[u][f], s_pre[u][h1[i]]-c_pre[u][h1[i]], s_r1[u][h1[i]]-c_r1[u][h1[i]]))
fr=np.array(fr); print('diff rows: fav shows-w/o-click pre %.2f r1 %.2f ; H1 item pre %.2f r1 %.2f'%tuple(fr.mean(0)))
# H1 computed using ONLY pre-round history (as a round-1-style emulation would see)  vs ours
def h1_pre(u,L):
    LL=[(it,c_pre[u][it],s_pre[u][it],lc) for it,c,s,lc in L if c_pre[u][it]>0]
    return pick(LL,6) if LL else None
w=lambda items: np.array([c==i for c,i in zip(x.clicked,items)],float)
wo=w(o); N=m.sum()
hp=np.array([h1_pre(u,L) if L else None for u,L in zip(x.user_id,x.cands)],object)
hp=np.where(pd.isna(hp),o,hp)
print('H1 on pre-round-only history vs ours: %+.2f pts'%(100*((w(hp)-wo)*m).sum()/N))
# rival coverage: other valid past-clicked items of the user that we did NOT offer -> on slate rate, by role
on=lambda i,s: i in s
ra=collections.defaultdict(list)
for L,oo,s,mm,hh in zip(x.cands,o,x.slate,md,h1):
    for it,*_ in L:
        if it==oo: continue
        role='mode' if it==mm else ('h1' if it==hh else 'other')
        ra[role].append(it in s)
print({k:(len(v),round(np.mean(v),3)) for k,v in ra.items()})
# coverage of OUR item when it is the mode and we offered it: proxy = how often mode item is on slate on rows where we offered something else
# bounds with flip share 0.53 (H1 share among non-ours clicks on diff rows)
w6=w(h1); onsl=np.array([a in s for a,s in zip(h1,x.slate)])
gain=(diff&m&onsl&(w6==1)).sum(); loss=(diff&m&(wo==1)).sum()
lossH=(diff&m&(wo==1)&onsl).sum()
flip=w6[diff&m&onsl&(wo==0)].mean()
print('gain',gain,'loss',loss,'flip share',round(flip,3))
for cov in [1.0,0.8,0.5,0.2]:
    print('cov=%.1f: est %+.2f'%(cov,100*(gain-loss+(1-cov)*lossH*flip)/N))
