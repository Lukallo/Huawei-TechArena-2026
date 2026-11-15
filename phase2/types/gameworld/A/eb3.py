src=open("eb.py").read().split("rows=[]")[0]
exec(src)
from collections import Counter, defaultdict
import hashlib
cnt=defaultdict(Counter); shw=defaultdict(Counter)
for u,t,c,items in zip(ev.u,ev.t,ev.c,ev["items"]):
    if t<CUT:
        if c is not None: cnt[u][c]+=1
        for i in items: shw[u][i]+=1
sh=Counter(); wn=Counter(); ush=defaultdict(Counter); uwn=defaultdict(Counter); E=[]
for u,t,items,c in zip(ev.u,ev.t,ev["items"],ev.c):
    if t<CUT or c is None or u not in info: continue
    E.append((u,t,set(items),c))
    for i in items: sh[i]+=1; ush[u][i]+=1
    wn[c]+=1; uwn[u][c]+=1
G=sum(wn.values())/sum(sh.values())
def rate(u,i):
    s=sh[i]-ush[u][i]; return (wn[i]-uwn[u][i])/s if s>=20 else G
def md(u,t,m,d=0.1):
    D=info[u]; best=None;bs=-1e18
    for i in D["ord"]:
        c=cnt[u][i]; num=c-m*(shw[u][i]-c)
        sc=num/(1+d*(t-D["lt"][i])/3600) if num>0 else num
        if sc>bs+1e-12: bs=sc;best=i
    return best
pol={"EB":lambda u,t:info[u]["EB"],"L":lambda u,t:info[u]["L"],"MD":lambda u,t:md(u,t,0.1),"MDE":lambda u,t:md(u,t,0.2 if t-CUT<36*3600 else 0.1)}
us=sorted(info); ix={u:j for j,u in enumerate(us)}; nU=len(us)
h=np.array([int(hashlib.md5(str(u).encode()).hexdigest(),16)%2 for u in us])
P={k:[f(u,t) for u,t,s,c in E] for k,f in pol.items()}
for k in ("MD","MDE"): print(k,"differs from L on",np.mean([a!=b for a,b in zip(P[k],P["L"])]),"; equals EB",np.mean([a==b for a,b in zip(P[k],P["EB"])]))
def acc(pa,pb,all_users=False):
    M=np.zeros((nU,3)); F=np.zeros((nU,3))
    for n,(u,t,s,c) in enumerate(E):
        a,b=P[pa][n],P[pb][n]
        if a==b: continue
        j=ix[u]
        if a in s and b in s: M[j]+=(1,c==a,c==b)
        fa=(c==a) if a in s else rate(u,a); fb=(c==b) if b in s else rate(u,b)
        F[j]+=(1,fa,fb)
    return M,F
rng=np.random.default_rng(0); B=[rng.integers(0,nU,nU) for _ in range(200)]
def rep(name,Z):
    f=lambda Z,m=slice(None):(lambda s:(s[1]-s[2])/s[0]*100)(Z[m].sum(0))
    d=f(Z); se=np.std([f(Z[b]) for b in B]); hv=[f(Z,h==q) for q in (0,1)]; s=Z.sum(0)
    print(f"{name}: n {int(s[0])}  A {100*s[1]/s[0]:.2f}  B {100*s[2]/s[0]:.2f}  A-B {d:+.2f} +- {se:.2f} (z {d/se:.1f})  halves {hv[0]:+.2f}/{hv[1]:+.2f}")
for pa,pb in (("EB","MD"),("EB","MDE"),("MD","L"),("MDE","L")):
    M,F=acc(pa,pb); print(f"== {pa}(A) vs {pb}(B), events where picks differ"); rep("matched",M); rep("fair",F)
