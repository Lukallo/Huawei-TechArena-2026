# 2-D state tables: is the decay driven by the exposure COUNTER or by the CLOCK? (round-2 input feedback = pre-round + round-1 pooled)
import json, collections, numpy as np, pandas as pd
F='C:/Users/luka/Documents/Huawei/phase-2-round-2-input/feedback.jsonl'
ev=[json.loads(l) for l in open(F,encoding='utf-8')]
ev.sort(key=lambda e:(e['user_id'],e['timestamp']))
rows=[]; cur=None
for e in ev:
    u=e['user_id']
    if u!=cur:
        cur=u; st={}; lastclk=None; nev=0
    t=e['timestamp']; c=e.get('clicked_item')
    if c:
        for it in e['displayed_items']:
            s=st.get(it)
            if s is None: rows.append((0,0,-1.,-1.,int(it==c),nev,-1. if lastclk is None else (t-lastclk)/3600))
            else: rows.append((s[0],s[1],(t-s[2])/3600 if s[2] else -1.,(t-s[3])/3600,int(it==c),nev,-1. if lastclk is None else (t-lastclk)/3600))
    for it in e['displayed_items']:
        s=st.get(it)
        if s is None: s=[0,0,None,t]; st[it]=s
        if it==c: s[0]+=1; s[1]=0; s[2]=t
        else: s[1]+=1
        s[3]=t
    if c: lastclk=t
    nev+=1
d=pd.DataFrame(rows,columns=['nclk','expo','h_clk','h_show','won','nev','h_userclk'])
d.to_pickle('state.pkl')
pd.set_option('display.width',250)
def tab(x,r,c,rb,cb):
    x=x.assign(R=pd.cut(x[r],rb,right=False),C=pd.cut(x[c],cb,right=False))
    g=x.groupby(['R','C'],observed=False).won.agg(['mean','size']).unstack()
    print((100*g['mean']).round(1).to_string()); print(g['size'].to_string())
eb=[0,1,2,3,6,1000]; hb=[0,3,12,24,48,96,1e6]
ck=d[d.nclk>0]
print('A clicked items: rows=expo since last click, cols=hours since last click'); tab(ck,'expo','h_clk',eb,hb)
for k in (1,2,3):
    print('A nclk==%d'%k); tab(ck[ck.nclk==k],'expo','h_clk',eb,hb)
print('A nclk>=4'); tab(ck[ck.nclk>=4],'expo','h_clk',eb,hb)
nv=d[(d.nclk==0)&(d.expo>0)]
print('B never clicked: rows=prior exposures, cols=hours since last exposure'); tab(nv,'expo','h_show',[1,2,3,6,1000],hb)
print('first exposure overall', d[(d.nclk==0)&(d.expo==0)].won.mean(), len(d[(d.nclk==0)&(d.expo==0)]))
