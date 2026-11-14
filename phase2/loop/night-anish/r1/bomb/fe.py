# within-user effect of # other past clicks on the slate on P(fav wins) (round-1 rows, fav on slate)
import numpy as np, pandas as pd
B='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r1/bomb/'
df=pd.read_pickle(B+'r1rows.pkl'); W=df[df.c.notna()&df.fav.notna()].copy()
sl=[s|{o} for s,o in zip(W.riv,W.o)]
W['k']=[len((p-{f})&s) for p,f,s in zip(W.past,W.fav,sl)]; W['on']=[f in s for f,s in zip(W.fav,sl)]
W=W[W.on]; W['y']=(W.fav==W.c).astype(float)
W['kd']=W.k-W.groupby('u').k.transform('mean'); W['yd']=W.y-W.groupby('u').y.transform('mean')
b=(W.kd*W.yd).sum()/(W.kd**2).sum()
rng=np.random.default_rng(0); us=W.u.unique(); g={u:x for u,x in W.groupby('u')[['kd','yd']]}
bs=[]
for _ in range(200):
    s=pd.concat([g[u] for u in rng.choice(us,len(us))]); bs.append((s.kd*s.yd).sum()/(s.kd**2).sum())
print(f'within-user slope dP(fav wins)/d(other past click on slate) = {b*100:.2f} pts (SE {np.std(bs)*100:.2f}), n={len(W)}, mean k {W.k.mean():.2f}')
