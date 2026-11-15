import sys, random, time
sys.path.insert(0,'C:/ta/night-luka/venue/solution')
import numpy as np, solution as S
class Cat:
    def __init__(s,n): s.keys=[f"i{k}" for k in range(n)]; s.d={k:i for i,k in enumerate(s.keys)}
    def lookup(s,k): return s.d.get(k,-1)
    def valid1(s,ci,t): return (ci*7+int(t//86400))%5!=0
def run(seed, n=3000, **kw):
    rnd=random.Random(seed); cat=Cat(30); T0=1.7e9
    ev={"user":[], "t":[], "displayed":[], "clicked":[]}
    for _ in range(6000):
        d=[f"i{rnd.randrange(30)}" for _ in range(4)]
        ev["user"].append(f"u{rnd.randrange(150)}"); ev["t"].append(T0+rnd.uniform(-5,4)*86400)
        ev["displayed"].append(d); ev["clicked"].append(rnd.choice(d) if rnd.random()<.4 else None)
    ev["t"]=np.array(ev["t"])
    x={"user":[f"u{rnd.randrange(200)}" for _ in range(n)], "t":np.array([T0+rnd.uniform(0,4)*86400 for _ in range(n)]), "rowout":list(range(n))}
    out=[rnd.choice(cat.keys+[None]) for _ in range(n)]
    sv=S.Solver.__new__(S.Solver); sv.s=dict(S.SETTINGS); sv.s.update(warm_rule="missdecay", new_user_item="prev_round"); sv.s.update(kw); sv.x=x; sv.cat=cat
    return sv._r3_rules(ev,out), x["t"], out
for seed in range(4):
  for g in (0.0,0.3):
    base,t,o=run(seed,warm_guard=g)
    assert run(seed,warm_guard=g,warm_early_h=0)[0]==base
    assert run(seed,warm_guard=g,warm_early_h=36,warm_early_m=0.1,warm_early_d=0.1)[0]==base
    alt=run(seed,warm_guard=g,warm_m=0.6,warm_d=0.9)[0]
    mix=run(seed,warm_guard=g,warm_early_h=36,warm_early_m=0.6,warm_early_d=0.9)[0]
    cut=t.min()+36*3600; e=t<cut
    assert all(mix[i]==(alt[i] if e[i] else base[i]) for i in range(len(t)))
    print(seed,g,"ok early",int(e.sum()),"alt!=base",sum(a!=b for a,b in zip(alt,base)),"mix!=base",sum(a!=b for a,b in zip(mix,base)), "changed vs in", base!=o)
    for h in ("36",36,1e9): assert run(seed,warm_early_h=h) is not None
# empty x_pred
sv=S.Solver.__new__(S.Solver); sv.s=dict(S.SETTINGS,warm_rule="missdecay",warm_early_h=36); sv.x={"user":[],"t":np.array([]),"rowout":[]}; sv.cat=Cat(3)
print("empty:",sv._r3_rules({"user":[],"t":np.array([]),"displayed":[],"clicked":[]},[]))
# NaN first
print("min nan-first:",min([float('nan'),1.0]))
# perf
import time
x=np.random.rand(75000)*4e5+1.7e9; t0=time.time(); xt=x.tolist(); min(xt); print("perf s",time.time()-t0)
