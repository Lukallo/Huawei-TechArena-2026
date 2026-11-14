# per-test-row table for emulated round 2 (history frozen at T). T=0 -> real round 1 (pre-round history only)
import pandas as pd, numpy as np, collections, sys
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
cat=pd.read_csv(I+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
# round-1 item popularity: distinct users whose R1 slates contain item
pop=collections.Counter()
for u,E in ev.items():
    s=set()
    for e in E:
        if e[3]: s|=set(e[1])
    pop.update(s)
toppop={it for it,_ in pop.most_common(50)}
def build(Td):
    T=R0+int(Td*86400); out=[]
    for u,E in ev.items():
        H=[e for e in E if e[0]<T]; Te=[e for e in E if e[0]>=T and e[3]]
        if not Te: continue
        n=collections.Counter(); last={}; shown=collections.Counter()
        for ts,sl,c,r1,_,_ in H:
            shown.update(sl)
            if c: n[c]+=1; last[c]=ts
        nev=len(H); ncl=sum(n.values()); lastclk=max(last.values()) if last else None
        for ts,sl,c,r1,rowid,ours in Te:
            V=[it for it in n if vf.get(it,9e18)<=ts<vt.get(it,0)]
            sls=set(sl)
            byf=sorted(V,key=lambda it:(-n[it],-last[it])); byr=sorted(V,key=lambda it:-last[it])
            F=byf[0] if V else None; R=byr[0] if V else None; F2=byf[1] if len(V)>1 else None
            onV=[it for it in byf if it in sls]
            r=dict(T=Td,rowid=rowid,user=u,ts=ts,day=(ts-R0)/86400,size=len(sl),clicked=c is not None,
                   nev=nev,ncl=ncl,nV=len(V),nclicked_items=len(n),topn=n[F] if F else 0,
                   gap=(ts-lastclk)/86400 if lastclk else np.nan, gapT=(T-lastclk)/86400 if lastclk else np.nan,
                   F_on=F in sls,F_won=F is not None and c==F,R_on=R in sls,R_won=R is not None and c==R,FR_same=F==R,
                   F2_on=F2 in sls,F2_won=F2 is not None and c==F2, F2n=n[F2] if F2 else 0,
                   ours_on=ours in sls, ours_won=c==ours,
                   win_past=c in V if c else False, win_rankf=byf.index(c) if (c and c in V) else -1,
                   win_shown=(c in shown) if c else False, win_n=n.get(c,0) if c else 0,
                   n_on=len(onV), bestOn_won=bool(onV) and c==onV[0], bestOn_n=n[onV[0]] if onV else 0,
                   # recency-best among on-slate
                   bestOnR_won=bool(onV) and c==max(onV,key=lambda it:last[it]),
                   n_shown_on=sum(1 for it in sls if it in shown and it not in n),
                   n_pop_on=sum(1 for it in sls if it in toppop and it not in n),
                   win_pop=(c in toppop) if c else False, win_popcnt=pop.get(c,0) if c else 0,
                   slate=tuple(sorted(sl)),click=c)
            out.append(r)
    return pd.DataFrame(out)
D=pd.concat([build(t) for t in [0.0,2.0,3.0,4.0]]); D.to_pickle('rows.pkl'); print(D.groupby('T').size())
