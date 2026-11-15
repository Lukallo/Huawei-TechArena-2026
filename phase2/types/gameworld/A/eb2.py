src=open("eb.py").read().split("rows=[]")[0]
exec(src)
from collections import Counter, defaultdict
cnt=defaultdict(Counter)
for u,t,c in zip(ev.u,ev.t,ev.c):
    if t<CUT and c is not None: cnt[u][c]+=1
for u,d in info.items():
    d["MC"]=max(d["ord"],key=lambda i:(cnt[u][i],d["lt"][i]))
print("EB==MC share (all users)",np.mean([d["EB"]==d["MC"] for d in info.values()]),"among EB!=L",np.mean([d["EB"]==d["MC"] for d in info.values() if d["EB"]!=d["L"]]))
print("MC!=L users",sum(d["MC"]!=d["L"] for d in info.values()))
# round2 clicked events
sh=Counter(); wn=Counter(); ush=defaultdict(Counter); uwn=defaultdict(Counter)
E=[]
for u,items,c in post:
    if c is None or u not in info: continue
    E.append((u,set(items),c))
    for i in items:
        sh[i]+=1; ush[u][i]+=1
    wn[c]+=1; uwn[u][c]+=1
G=sum(wn.values())/sum(sh.values())
def rate(u,i):
    s=sh[i]-ush[u][i]
    return (wn[i]-uwn[u][i])/s if s>=20 else G
import hashlib
us=sorted(info); ix={u:j for j,u in enumerate(us)}; nU=len(us)
h=np.array([int(hashlib.md5(str(u).encode()).hexdigest(),16)%2 for u in us])
# accumulators per user: matched n, wins EB, wins L, wins MC ; fair n, sums
def acc(pa,pb):
    M=np.zeros((nU,3)); F=np.zeros((nU,3))
    for u,s,c in E:
        d=info[u]
        if d[pa]==d[pb]: continue
        a,b=d[pa],d[pb]; j=ix[u]
        if a in s and b in s: M[j]+=(1,c==a,c==b)
        fa=(c==a) if a in s else rate(u,a); fb=(c==b) if b in s else rate(u,b)
        F[j]+=(1,fa,fb)
    return M,F
rng=np.random.default_rng(0); B=[rng.integers(0,nU,nU) for _ in range(200)]
def rep(name,Z):
    f=lambda Z,m=slice(None):(lambda s:(s[1]-s[2])/s[0]*100)(Z[m].sum(0))
    d=f(Z); se=np.std([f(Z[b]) for b in B]); hv=[f(Z,h==q) for q in (0,1)]; s=Z.sum(0)
    print(f"{name}: n {int(s[0])}  A {100*s[1]/s[0]:.2f}  B {100*s[2]/s[0]:.2f}  A-B {d:+.2f} +- {se:.2f} (z {d/se:.1f})  halves {hv[0]:+.2f}/{hv[1]:+.2f}")
for pa,pb in (("EB","L"),("MC","L"),("EB","MC")):
    M,F=acc(pa,pb); print(f"== {pa} (A) vs {pb} (B), differing users"); rep("(1) matched",M); rep("(2) fair",F)
