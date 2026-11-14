import pandas as pd, numpy as np
from collections import Counter, defaultdict
W='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_fable'
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
m=pd.read_pickle(f'{W}/m.pkl'); fb=pd.read_pickle(f'{W}/fb.pkl'); cat=pd.read_csv(f'{D}/r2in/catalog.csv').set_index('itemID')
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
R1=1736380800
# e: n, shows, last, shows_in_clicked_events, sum(1/|S|) over shows, n_r1, shows_r1
st=defaultdict(lambda: defaultdict(lambda:[0,0,0,0,0.0,0,0]))
for u,t,s,ci in zip(fb.user_id,fb.timestamp,fb.displayed_items,fb.clicked_item):
    ck=isinstance(ci,str)
    for i in s:
        e=st[u][i]; e[1]+=1; e[4]+=1/len(s)
        if ck: e[3]+=1
        if t>=R1: e[6]+=1
    if ck:
        e=st[u][ci]; e[0]+=1; e[2]=max(e[2],t)
        if t>=R1: e[5]+=1
def mk(f):
    def rule(u,t):
        best=None;bs=None
        for i,e in st[u].items():
            if e[0]==0 or i not in vf or not (vf[i]<=t<=vt[i]): continue
            s=f(i,e)
            if bs is None or s>bs: bs=s;best=i
        return best
    return rule
rules={}
for s in [3,4,6,8,12,16,24,40]: rules[f'ctr_shows+{s}']=mk(lambda i,e,s=s:(e[0]/(e[1]+s),e[0],e[2]))
for s in [2,4,8]: rules[f'ctr_clickedEvShows+{s}']=mk(lambda i,e,s=s:(e[0]/(e[3]+s),e[0],e[2]))
for s in [1,2,4]: rules[f'n/(sum1overS+{s})']=mk(lambda i,e,s=s:(e[0]/(e[4]+s),e[0],e[2]))
for a in [0.1,0.2,0.3]: rules[f'n-{a}*shows']=mk(lambda i,e,a=a:(e[0]-a*e[1],e[0],e[2]))
for s in [4,8]: rules[f'r1x2_ctr+{s}']=mk(lambda i,e,s=s:((e[0]+e[5])/(e[1]+e[6]+s),e[0],e[2]))
w=m[m.seg=='warm']; c=w[w.clicked.notna()].copy(); c['ours']=c.hit.astype(float)
rng=np.random.default_rng(1)
def boot(df,col,B=500):
    g=df.groupby('user_id')[col].agg(['sum','size']); s=g['sum'].values; n=g['size'].values
    idx=rng.integers(0,len(g),(B,len(g)))
    return 100*s.sum()/n.sum(), (100*s[idx].sum(1)/n[idx].sum(1)).std()
sel=c.day<=3; con=c.day>=4
res={}
for name,r in rules.items():
    it=np.array([r(u,t) for u,t in zip(c.user_id,c.timestamp)],dtype=object)
    on=np.array([i in s for i,s in zip(it,c.slate)])
    win=((c.clicked.values==it)&on).astype(float)
    c[name]=win; c[name+'_d']=win-c.ours; c[name+'_on']=on; c[name+'_it']=it
    ds=boot(c[sel],name+'_d'); d=boot(c[con],name+'_d')
    # among rows where differs from ours: on-slate share, win rate when on slate, our win rate there
    df=it!=c.our.values
    print('%-24s same %5.1f on %5.1f | sel %+5.2f ±%4.2f | conf %+5.2f ±%4.2f | differ rows: on-slate %4.1f%%, rule wins(on) %4.1f%%, ours wins %4.1f%%, ours wins where rule off-slate %4.1f%%' % (name,100*(~df).mean(),100*on.mean(),*ds,*d,100*on[df].mean(),100*win[df&on].mean(),100*c.ours[df&on].mean(),100*c.ours[df&~on].mean()))
c.to_pickle(f'{W}/warm_rules2.pkl')
