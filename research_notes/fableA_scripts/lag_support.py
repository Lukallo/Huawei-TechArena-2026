"""F2: lag support. Frames (pipeline.py:723-730, 840-848): for cut c in C1..C(end-1), targets = each user's FIRST event in [c, end) (+ all events in [c, c+24h) under TARGETS=all).
So a frame at cut c holds first-event lags up to (end - c). Compare training-lag support with the scored lag mix for: C3 test cache (end C3, score first events in [C3,C7)), v_ (end C4, pool), d6_ (end C6), final (end C7, eval)."""
import numpy as np
D="dl/data/data/"; T=np.load(D+"train.npz"); E=np.load(D+"eval.npz")
ets=T["e_ts"]; eu=T["e_user"]; C0=1737331200; H=3600; DAY=86400; C=lambda k: C0+k*DAY
def first_events(a,b,ts=ets,us=eu):
    m=np.where((ts>=a)&(ts<b))[0]; o=m[np.argsort(ts[m],kind="stable")]; _,i=np.unique(us[o],return_index=True); return o[i]
bins=[0,24,48,72,96,120,144,168]
def hist(l): h=np.histogram(l,bins=bins)[0]; return h
def show(name,end_k,score):
    rows=[]
    for k in range(1,end_k):
        fe=first_events(C(k),C(end_k)); rows.append((ets[fe]-C(k))/H)
        w=np.where((ets>=C(k))&(ets<C(k)+DAY))[0]; rows.append((ets[w]-C(k))/H)   # TARGETS=all extra rows (lag < 24h)
    tl=np.concatenate(rows); th=hist(tl)
    sh=hist(score); print(f"\n{name}: training frames C1..C{end_k-1}, max train lag {tl.max():.0f} h")
    print("  lag bucket h   : " + " ".join(f"{a:>3d}-{b:<3d}" for a,b in zip(bins[:-1],bins[1:])))
    print("  train events % : " + " ".join(f"{100*x/th.sum():7.2f}" for x in th))
    print("  scored events %: " + " ".join(f"{100*x/sh.sum():7.2f}" for x in sh))
    unsupported=sum(s for s,t in zip(sh,th) if t==0)/sh.sum(); thin=sum(s for s,t in zip(sh,th) if 0<t<0.02*th.sum())/sh.sum()
    print(f"  scored share in buckets with NO training rows {100*unsupported:.1f} %, with < 2 % of training rows {100*thin:.1f} %")
show("C3 test cache (box1/box4 F2)",3,(ets[first_events(C(3),C(7))]-C(3))/H)
Z=np.load("dl/box_pool.npz"); r_ev=T["r_ev"]; pe=r_ev[Z["va_rowidx"]].reshape(-1,10)[:,0]
show("v_ cache (VAL_DAY 4, pool)",4,(ets[pe]-C(4))/H)
d6=np.load("dl/box5_d6_rows.npy"); de=r_ev[d6].reshape(-1,10)[:,0]
show("d6_ cache (VAL_DAY 6)",6,(ets[de]-C(6))/H)
show("final cache (eval, end C7)",7,(E["e_ts"]-C(7))/H)
print("\neval events:",len(E["e_ts"]),"| eval users unique:",len(np.unique(E["e_user"])),"| eval lag range h",((E["e_ts"].min()-C(7))/H).round(1),((E["e_ts"].max()-C(7))/H).round(1))
