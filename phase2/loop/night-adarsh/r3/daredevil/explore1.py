import pandas as pd, numpy as np, collections, json
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'
ev=pd.read_pickle(H+'ev.pkl')
R0=1736380800; DAY=86400
cat=pd.read_parquet('C:/ta/data/r1in/catalog.parquet')
print(cat.dtypes); print(len(cat)); print(cat.describe().T.iloc[:, :8])
# basic: pre vs pooled
pre=[e for E in ev.values() for e in E if not e[3]]; r1=[e for E in ev.values() for e in E if e[3]]
print('pre',len(pre),'click rate',np.mean([e[2] is not None for e in pre]),'slate size',np.mean([len(e[1]) for e in pre]))
print('r1',len(r1),'click rate',np.mean([e[2] is not None for e in r1]),'slate size',np.mean([len(e[1]) for e in r1]))
print('pre ts range',(min(e[0] for e in pre)-R0)/DAY,(max(e[0] for e in pre)-R0)/DAY)
# click rate by slate size (r1)
d=collections.defaultdict(list)
for e in r1: d[len(e[1])].append(e[2] is not None)
print('r1 click rate by slate size',{k:(len(v),round(np.mean(v),3)) for k,v in sorted(d.items())})
# position bias
pos=collections.Counter(); tot=collections.Counter()
srt=0;n=0
for e in r1:
    L=len(e[1]); n+=1; srt+= list(e[1])==sorted(e[1])
    if e[2] is not None and L==5:
        pos[e[1].index(e[2])]+=1
print('sorted slate share',srt/n,'click pos dist for size-5',sorted(pos.items()))
# our offer position
op=collections.Counter()
for e in r1:
    if e[5] in e[1]: op[(len(e[1]), e[1].index(e[5]))]+=1
print('our offer position (size,pos)',sorted(op.items())[:40])
# users
nu=len(ev); cold=sum(1 for E in ev.values() if not any(not e[3] for e in E)); r1u=sum(1 for E in ev.values() if any(e[3] for e in E))
print('users',nu,'users w/o pre-round',cold,'r1 users',r1u, 'r1 users cold', sum(1 for E in ev.values() if any(e[3] for e in E) and not any(not e[3] for e in E)))
# click rate per row for cold vs warm r1 users, by day
c=collections.defaultdict(list)
for u,E in ev.items():
    co = not any(not e[3] for e in E)
    k=0
    for e in E:
        if e[3]:
            c[(co, int((e[0]-R0)//DAY))].append(e[2] is not None); k+=1
print({k:(len(v),round(np.mean(v),3)) for k,v in sorted(c.items())})
