import numpy as np, pandas as pd, collections
B='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r1/bomb/'
df=pd.read_pickle(B+'r1rows.pkl'); C=df[df.c.notna()].copy()
print('clicked rows',len(C),'of',len(df))
sl=[s|{o} for s,o in zip(C.riv,C.o)]
for name,col in [('ours r1',C.o),('fav',C.fav),('recent',C.rec),('second',C.sec)]:
    on=np.array([x is not None and x in s for x,s in zip(col,sl)]); w=np.array(col==C.c)
    print(f'  policy {name:8s} on-slate {on.mean()*100:.1f}  LB(score on round-1 slates) {w.mean()*100:.2f}')
# global #1 hit per day
W=C[C.fav.notna()].copy(); sl=[s|{o} for s,o in zip(W.riv,W.o)]
W['k_other']=[len((p-{f})&s) for p,f,s in zip(W.past,W.fav,sl)]
W['fav_on']=[f in s for f,s in zip(W.fav,sl)]; W['sec_on']=[x is not None and x in s for x,s in zip(W.sec,sl)]
W['fw']=W.fav==W.c; W['sw']=W.sec==W.c; W['ow']=[c in (p-{f}) for c,p,f in zip(W.c,W.past,W.fav)]
print('warm clicked rows, fav on slate: P(fav wins) by # other valid past clicks on slate')
g=W[W.fav_on].groupby(W.k_other.clip(upper=4)).agg(n=('fw','size'),fav=('fw','mean'),other_past=('ow','mean'))
print((g.assign(fav=g.fav*100,other_past=g.other_past*100)).round(1).to_string())
print('fav and sec both on slate: fav vs sec win by topcnt ratio')
X=W[W.fav_on&W.sec_on].copy()
# need counts: recompute ratio not stored; use nv as proxy bucket
print(X.groupby(X.nv.clip(upper=8)).agg(n=('fw','size'),fav=('fw','mean'),sec=('sw','mean')).round(3).to_string())
