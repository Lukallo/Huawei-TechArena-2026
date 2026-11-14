import pandas as pd, numpy as np, sys
from collections import Counter, defaultdict
W='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_fable'
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
m=pd.read_pickle(f'{W}/m.pkl'); fb=pd.read_pickle(f'{W}/fb.pkl'); cat=pd.read_csv(f'{D}/r2in/catalog.csv').set_index('itemID')
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
R1=1736380800; T0=1736812800
# per user-item stats
st=defaultdict(lambda: defaultdict(lambda:[0,0,0,0,0,0.0]))  # n, shows, last, n_r1, shows_r1, 
for u,t,s,ci in zip(fb.user_id,fb.timestamp,fb.displayed_items,fb.clicked_item):
    for i in s:
        e=st[u][i]; e[1]+=1
        if t>=R1: e[4]+=1
    if isinstance(ci,str):
        e=st[u][ci]; e[0]+=1; e[2]=max(e[2],t)
        if t>=R1: e[3]+=1
        e[5]+=0.5**((T0-t)/86400/2.0)
gshow=Counter(); gclk=Counter()
for s,ci in zip(fb.displayed_items,fb.clicked_item):
    gshow.update(s)
    if isinstance(ci,str): gclk[ci]+=1
gctr={i:gclk[i]/gshow[i] for i in gshow}
def mk(f, pool='clicked'):
    def rule(u,t):
        best=None;bs=None
        for i,e in st[u].items():
            if pool=='clicked' and e[0]==0: continue
            if i not in vf or not (vf[i]<=t<=vt[i]): continue
            s=f(i,e)
            if bs is None or s>bs: bs=s;best=i
        return best
    return rule
rules={
 'A_mostclicked_tie_recent': mk(lambda i,e:(e[0],e[2])),
 'B_last_clicked': mk(lambda i,e:(e[2],e[0])),
 'C_r1clicks_then_all': mk(lambda i,e:(e[3],e[0],e[2])),
 'D_userCTR_raw': mk(lambda i,e:(e[0]/e[1],e[0])),
 'E_userCTR_s1': mk(lambda i,e:(e[0]/(e[1]+1),e[0])),
 'E_userCTR_s2': mk(lambda i,e:(e[0]/(e[1]+2),e[0])),
 'E_userCTR_s4': mk(lambda i,e:(e[0]/(e[1]+4),e[0])),
 'F_decay_hl2d': mk(lambda i,e:(e[5],e[0])),
 'G_r1CTR_s1': mk(lambda i,e:(e[3]/(e[4]+1),e[0]/(e[1]+1))),
 'H_clicks_minus_halfnonclickshows': mk(lambda i,e:(e[0]-0.5*(e[1]-e[0]),e[0])),
 'I_clicks_x_gctr': mk(lambda i,e:(e[0]*gctr[i],e[0])),
 'J_userCTRs1_allshown': mk(lambda i,e:(e[0]/(e[1]+1),e[0]),pool='all'),
}
w=m[m.seg=='warm']; c=w[w.clicked.notna()].copy()
rng=np.random.default_rng(1)
def boot(df,col,B=500):
    g=df.groupby('user_id')[col].agg(['sum','size']); s=g['sum'].values; n=g['size'].values
    idx=rng.integers(0,len(g),(B,len(g)))
    return 100*s.sum()/n.sum(), (100*s[idx].sum(1)/n[idx].sum(1)).std()
out={}
sel=c.day<=3; con=c.day>=4
print('warm clicked rows select',sel.sum(),'confirm',con.sum())
print('%-34s %8s %8s | %14s %14s | %14s' % ('rule','same_as_ours%','on_slate%','SELECT d1-3','CONFIRM d4-5','diff vs ours conf'))
c['ours']=c.hit.astype(float)
for name,r in rules.items():
    it=[r(u,t) for u,t in zip(c.user_id,c.timestamp)]
    c[name+'_it']=it
    on=np.array([i in s if i else False for i,s in zip(it,c.slate)])
    win=((c.clicked.values==np.array(it,dtype=object))&on).astype(float)
    c[name]=win; c[name+'_d']=win-c.ours
    a=boot(c[sel],name); b=boot(c[con],name); d=boot(c[con],name+'_d'); ds=boot(c[sel],name+'_d')
    print('%-34s %8.1f %8.1f | %6.2f ±%5.2f | %6.2f ±%5.2f | sel %+5.2f ±%4.2f conf %+5.2f ±%4.2f' % (name,100*np.mean(np.array(it,dtype=object)==c.our.values),100*on.mean(),*a,*b,*ds,*d))
print('ours: select %.2f ±%.2f confirm %.2f ±%.2f'%(*boot(c[sel],'ours'),*boot(c[con],'ours')))
c.to_pickle(f'{W}/warm_rules.pkl')
