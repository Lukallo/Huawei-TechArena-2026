import sys; sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import re
src=open('tests.py').read().split("t=time.time()")[0]
exec(src)
_t=open("tests.py").read(); exec(_t[_t.index("def build_table"):_t.index("def mk_table")])
def restrict(score_of_user, k):
    """argmax of alt score among missdecay top-k valid past clicks"""
    def pick(h,ts,valid):
        cand=sorted(((ms(v),v[4],it) for it,v in h.stats.items() if v[0]>0 and valid(it,ts)),reverse=True)[:k]
        if len(cand)<2: return None
        f=score_of_user(h)
        return max(cand,key=lambda x:(f(x[2]),x[0],x[1]))[2]
    return pick
idm={id(h):u for u,h in H.items()}
def mnl_scores(lam,mu,hl=None):
    TH={u:fit(h,lam,mu,hl,True,False) for u,h in H.items() if any(e[2] is not None for e in h.events)}
    return lambda h:(lambda it,th=TH[idm[id(h)]]:round(th.get(it,-9),6))
def tbl_scores(cap,alpha,co):
    N,K=build_table(cap,co); p0=sum(K.values())/sum(N.values())
    def f(h):
        st=h.stats
        def g(it):
            v=st[it]; key=(min(v[0],cap[0]),min(v[1]-v[0],cap[1]),min(v[2],cap[2]))
            return round((K.get(key,0)+alpha*p0)/(N.get(key,0)+alpha),4)
        return g
    return f
for lam,mu in [(3,-2),(10,-1),(10,-2),(3,-3)]:
    S=mnl_scores(lam,mu)
    for k in (2,3,99): rep(f"H1 MNL lam={lam} mu={mu} top{k}",restrict(S,k))
S=mnl_scores(1,-1)
for k in (2,3): rep(f"H1 MNL lam=1 mu=-1 top{k}",restrict(S,k))
S=tbl_scores((6,6,6),20,False)
for k in (2,3,99): rep(f"H2 table all-events top{k}",restrict(S,k))
S=tbl_scores((6,6,6),20,True)
for k in (2,3): rep(f"H2 table clicked-only top{k}",restrict(S,k))
