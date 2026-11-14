import pandas as pd, numpy as np
from collections import defaultdict
W='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_fable'
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
m=pd.read_pickle(f'{W}/m.pkl'); fb=pd.read_pickle(f'{W}/fb.pkl'); cat=pd.read_csv(f'{D}/r2in/catalog.csv').set_index('itemID')
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
st=defaultdict(lambda: defaultdict(lambda:[0,0,0]))
for u,t_,s,ci in zip(fb.user_id,fb.timestamp,fb.displayed_items,fb.clicked_item):
    for i in s: st[u][i][1]+=1
    if isinstance(ci,str): e=st[u][ci]; e[0]+=1; e[2]=max(e[2],t_)
gorder=[i for i in fb.clicked_item.value_counts().index if i in vf]
def warm_rule(u,t,s=6):
    best=None;bs=None
    for i,e in st[u].items():
        if e[0]==0 or i not in vf or not (vf[i]<=t<=vt[i]): continue
        sc=(e[0]/(e[1]+s),e[0],e[2])
        if bs is None or sc>bs: bs=sc;best=i
    return best
def pop(t,u=None,maxshown=None):
    for i in gorder:
        if vf[i]<=t<=vt[i] and (maxshown is None or st[u].get(i,[0,0,0])[1]<=maxshown): return i
c=m[m.clicked.notna()].copy(); c['ours']=c.hit.astype(float)
new=[]
for u,t,seg,o in zip(c.user_id,c.timestamp,c.seg,c.our):
    if seg=='warm': new.append(warm_rule(u,t) or pop(t))
    elif seg=='cold': new.append(pop(t))
    else: new.append(o)
c['new']=new
c['on']=[i in s for i,s in zip(c.new,c.slate)]
c['x']=((c.new==c.clicked)&c.on).astype(float); c['d']=c.x-c.ours
rng=np.random.default_rng(0)
def boot(df,col,B=1000):
    x=df.groupby('user_id')[col].agg(['sum','size']); s=x['sum'].values; n=x['size'].values
    idx=rng.integers(0,len(x),(B,len(x)))
    return 100*s.sum()/n.sum(), (100*s[idx].sum(1)/n[idx].sum(1)).std()
print('COMBINED (warm ctr+6, cold most-clicks) on-slate %.1f%%'%(100*c.on.mean()))
for nm,df in [('all',c),('sel d1-3',c[c.day<=3]),('conf d4-5',c[c.day>=4])]:
    print(nm,'ours %.2f ±%.2f new %.2f ±%.2f diff %+.2f ±%.2f'%(*boot(df,'ours'),*boot(df,'x'),*boot(df,'d')))
# contribution in overall points by segment
for seg in ['warm','cold']:
    cc=c.copy(); cc.loc[cc.seg!=seg,'d']=0
    print(seg,'overall-point contribution: all %+.2f ±%.2f | sel %+.2f ±%.2f | conf %+.2f ±%.2f'%(*boot(cc,'d'),*boot(cc[cc.day<=3],'d'),*boot(cc[cc.day>=4],'d')))
# warm: off-slate rows
w=c[c.seg=='warm']; print('warm: rule differs from ours %.1f%%; rule off-slate (counted as loss) %.1f%% of warm clicked rows'%(100*(w.new!=w.our).mean(),100*(~w.on).mean()))
# H3 seen_noclick
g=c[c.seg=='seen_noclick'].copy()
for ms in [0,2,5]:
    it=np.array([pop(t,u,ms) for u,t in zip(g.user_id,g.timestamp)],dtype=object)
    on=np.array([i in s for i,s in zip(it,g.slate)]); g['x']=((it==g.clicked.values)&on).astype(float); g['d']=g.x-g.ours
    print('seen_noclick: most-clicks item shown<=%d times to user: on-slate %.1f%% | sel %.2f ±%.2f conf %.2f ±%.2f | diff all %+.2f ±%.2f'%(ms,100*on.mean(),*boot(g[g.day<=3],'x'),*boot(g[g.day>=4],'x'),*boot(g,'d')), [(i[-8:],n) for i,n in pd.Series(it).value_counts().head(3).items()])
print('seen_noclick ours sel %.2f ±%.2f conf %.2f ±%.2f'%(*boot(g[g.day<=3],'ours'),*boot(g[g.day>=4],'ours')))
# R3 cold ranking: all clicks through end of r2 (feedback + r2 labels)
tot=fb.clicked_item.value_counts().add(c.clicked.value_counts(),fill_value=0).sort_values(ascending=False)
print('R3 cold candidates by total clicks to date:',[(i[-8:],int(n),'r2 valid_to day %.2f'%((vt.get(i,0)-1736812800)/86400)) for i,n in tot.head(6).items()])
print('full ids:',[i for i in tot.head(6).index])
