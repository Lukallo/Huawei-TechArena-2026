import pandas as pd, numpy as np, collections
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
ev=pd.read_pickle(S+'r2policy/ev.pkl')
srt=0;n=0;same=0;ns=0; pre_sz=collections.Counter(); 
ordpairs=collections.Counter()
for u,E in ev.items():
    seen={}
    for e in E:
        if not e[3]:
            pre_sz[len(e[1])]+=1; continue
        n+=1; srt+= list(e[1])==sorted(e[1])
        k=frozenset(e[1])
        if k in seen: ns+=1; same+= seen[k]==e[1]
        seen[k]=e[1]
print('pooled',n,'sorted share',srt/n,'same-set repeats',ns,'same order',same/max(ns,1))
print('pre-round sizes',dict(sorted(pre_sz.items())))
# is pos related to global popularity (number of slates containing item)?
g=collections.Counter(it for E in ev.values() for e in E if e[3] for it in e[1])
rk=[];
for u,E in ev.items():
    for e in E:
        if e[3] and len(e[1])>=3:
            c=[g[i] for i in e[1]]; rk.append(np.corrcoef(np.arange(len(c)),c)[0,1])
print('mean corr(pos, global shows)', np.nanmean(rk))
# example (2 lines)
E=ev[next(iter(ev))]; print([e[1] for e in E if e[3]][:2])
# user's pre-round clicked items position; pos of items the user clicked before
pp=collections.Counter(); 
for u,E in ev.items():
    past=set()
    for e in E:
        if e[3] and len(e[1])==5:
            for i,it in enumerate(e[1]):
                if it in past: pp[i]+=1
        if e[2]: past.add(e[2])
print('pos of past-clicked items in size-5', dict(sorted(pp.items())))
