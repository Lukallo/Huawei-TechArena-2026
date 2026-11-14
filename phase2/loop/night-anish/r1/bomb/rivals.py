# Characterise rival offers in round 1: rival items = pooled slate minus our offer. Features from PRE-ROUND history
# (what rivals saw at round-1 x_pred time).
import collections, numpy as np, pandas as pd
H='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness/'
R0=1736380800; DAY=86400
ev=pd.read_pickle(H+'ev.pkl')
cat=pd.read_parquet('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r1in/catalog.parquet',columns=['itemID','valid_from','valid_to'])
cv=dict(zip(cat.itemID,zip(cat.valid_from,cat.valid_to)))
valid=lambda it,ts:(lambda v:v is not None and v[0]<=ts<v[1])(cv.get(it))
gcl=collections.Counter(); gsh=collections.Counter()
for u,E in ev.items():
    for (ts,sl,c,r1,rid,o) in E:
        if ts<R0:
            gsh.update(sl)
            if c: gcl[c]+=1
# per-day global top-K valid items by pre-round clicks
days=range(5); topk={}
for d in days:
    t=R0+d*DAY+DAY//2
    vv=[i for i,_ in gcl.most_common(3000) if valid(i,t)]
    topk[d]=(set(vv[:1]),set(vv[:5]),set(vv[:20]))
# rival offers' daily popularity (how many rows' rival sets contain the item that day) - computed in pass 1
rows=[]
for u,E in ev.items():
    cnt=collections.Counter(); last={}; shown=set(); clicks=[]
    for (ts,sl,c,r1,rid,o) in E:
        if ts<R0:
            shown.update(sl)
            if c: cnt[c]+=1; last[c]=ts; clicks.append(c)
            continue
        if not r1: continue
        vv=[i for i in cnt if valid(i,ts)]
        fav=max(vv,key=lambda i:(cnt[i],last[i])) if vv else None
        rec=max(vv,key=lambda i:last[i]) if vv else None
        sv=sorted(vv,key=lambda i:(-cnt[i],-last[i])); sec=sv[1] if len(sv)>1 else None
        d=int((ts-R0)//DAY)
        riv=set(sl)-{o}
        rows.append(dict(u=u,rid=rid,ts=ts,d=d,c=c,o=o,n=len(sl),nriv=len(riv),riv=riv,fav=fav,rec=rec,sec=sec,
                         past=set(vv),shown=shown&set(sl),warm=fav is not None,nv=len(vv)))
df=pd.DataFrame(rows)
# day-level rival popularity
dayc={d:collections.Counter() for d in days}
for r in df.itertuples(): dayc[r.d].update(r.riv)
nday=df.groupby('d').size().to_dict()
cls=collections.Counter(); clsw=collections.Counter()
for r in df.itertuples():
    t1,t5,t20=topk[r.d]
    for i in r.riv:
        if i==r.fav: k='fav(most-clicked)'
        elif i==r.rec: k='most-recent click'
        elif i in r.past: k='other past click'
        elif i in r.shown: k='shown-never-clicked'
        elif i in t1: k='global #1 hit'
        elif i in t5: k='global top5 hit'
        elif i in t20: k='global top20 hit'
        elif dayc[r.d][i]/nday[r.d]>0.05: k='day-popular rival item(>5% rows)'
        else: k='other'
        cls[k]+=1
        if i==r.c: clsw[k]+=1
tot=sum(cls.values()); totw=sum(clsw.values())
print(f'rows {len(df)} warm {df.warm.mean()*100:.1f}%  slate size {df.n.mean():.2f}  rival-distinct items {df.nriv.mean():.2f}')
print('class shares of rival item-slots (all rows) | share of rival wins | win rate per offer')
for k,v in cls.most_common(): print(f'  {k:34s} {v/tot*100:5.1f}%  wins {clsw[k]/max(totw,1)*100:5.1f}%  wr {clsw[k]/v*100:5.1f}%')
W=df[df.warm]
print('warm rows: per-row coverage by rivals')
for k in ['fav','rec','sec']:
    m=W[k].notna()&(W[k]!=W.o)
    print(f'  {k} in rival set (rows where ours!={k}, n={m.sum()}): {np.mean([x in s for x,s in zip(W[k][m],W.riv[m])])*100:.1f}%')
print(f'  all valid past clicks on slate: {np.mean([p<=set(s)|{o} for p,s,o in zip(W.past,W.riv,W.o)])*100:.1f}%; n valid past {W.nv.mean():.2f}')
print(f'  #past clicks among rival items: mean {np.mean([len(p&s) for p,s in zip(W.past,W.riv)]):.2f}')
C=df[~df.warm]
print('cold rows rival classes: global top20 share', np.mean([len(s&topk[d][2])/max(len(s),1) for s,d in zip(C.riv,C.d)]))
# top rival items overall
allc=collections.Counter()
for s in df.riv: allc.update(s)
print('top 8 rival items: share of rows', [round(v/len(df)*100,1) for _,v in allc.most_common(8)])
df.to_pickle('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r1/bomb/r1rows.pkl')
