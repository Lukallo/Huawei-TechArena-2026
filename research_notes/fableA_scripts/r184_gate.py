"""tyler's R184 read: cold-only LGBM (box1) as a GATED REPLACEMENT on cold events.
Registered form (17:04): cand = P5 + g*(z_std - P5_std)*s_ev*1[cold]  (within-event standardised z=probit-rank(score) and P5; s_ev = P5's within-event sd,
so g=1 replaces P5's within-event ordering on cold events by the specialist's). Secondary: plain cold-only offset ADD g*probit-rank(score)*1[cold].
Legs: std / delay-w / activity-w confirm on the other pair, per-half bootstrap P, event-shuffle cost (net >= 2x cost), P5-like d6 (fresh events), cold-slice read."""
import sys, os, hashlib, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
md5=lambda p: hashlib.md5(open(p,"rb").read()).hexdigest()[:8]
def need(p,m): assert md5(p)==m, (p,md5(p)); return np.load(p)
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows]; evs=ev.reshape(-1,10)[:,0]; N=len(y); E=N//10
p5=np.load("dl/box2_PROBE_P5_va.npy").astype(float)
new=need("dl/R184_cold_va.npy","d14bfb9a").astype(float).ravel(); cm=need("dl/R184_coldmask_va.npy","d14431b8").astype(bool)
assert len(new)==N==len(cm) and np.isfinite(new).all()
cm10=cm.reshape(-1,10); assert (cm10.all(1)|(~cm10).any(1)).all(); ce=cm10.all(1)  # cold is per event
f=fold(ev); fe=fold(evs)
wd=need("dl/vincent_delayw_va.npy","0cdf0336"); wa=need("dl/butch_actw4d_fine_va.npy","bd621b61")
pr=lambda x: norm.ppf(rankdata(x)/(len(x)+1))
def wstd(x):
    x10=x.reshape(-1,10); return ((x10-x10.mean(1,keepdims=True))/(x10.std(1,keepdims=True)+1e-9)).ravel(), x10.std(1)
z=pr(new); zs,_=wstd(z); ps,s_ev=wstd(p5)
print(f"== R184 va d14bfb9a: cold events {ce.mean():.3f} (rows {cm.mean():.3f}); h_len of cold events: mean {hl[evs][ce].mean():.2f}, max {hl[evs][ce].max()}, warm mean {hl[evs][~ce].mean():.2f}")
yc=y[cm]; print(f"   alone AUC all {AUC(y,new):.5f} | within cold rows: R184 {AUC(yc,new[cm]):.5f} vs P5 {AUC(yc,p5[cm]):.5f} | corr(z,P5) cold rows {np.corrcoef(z[cm],p5[cm])[0,1]:.4f}, within-event corr(zs,ps) cold {np.corrcoef(zs[cm],ps[cm])[0,1]:.4f}")
D_rep=(zs-ps)*np.repeat(s_ev,10)*cm      # registered replacement delta (g=1 -> full replacement on cold events)
D_add=z*cm                               # plain cold-only ADD
y10=y.reshape(-1,10); p510=p5.reshape(-1,10)
def boot(delta_fn,mask_ev,B=300,seed=0):
    rng=np.random.default_rng(seed); idx=np.where(mask_ev)[0]; return np.mean([delta_fn(rng.choice(idx,len(idx)))>0 for _ in range(B)])
def legs(arm10,label):
    res={}
    for tag,w in [("std",None),("delayw",wd),("actw",wa)]:
        per=[]
        for h in range(4):
            m=fe==h; yy=y10[m].ravel(); ww=None if w is None else w.reshape(-1,10)[m].ravel()
            per.append(AUC(yy,arm10[m].ravel(),sample_weight=ww)-AUC(yy,p510[m].ravel(),sample_weight=ww))
        res[tag]=np.array(per)*1e5
    P=[boot(lambda s: AUC(y10[s].ravel(),arm10[s].ravel())-AUC(y10[s].ravel(),p510[s].ravel()), fe==h, seed=h) for h in range(4)]
    print(f"{label}: std per half e-5 {np.round(res['std'],1)} | delayw {np.round(res['delayw'],1)} | actw {np.round(res['actw'],1)} | boot P {np.round(P,2)}",flush=True)
    m=ce; print(f"   cold-slice (cold events only, {m.sum()} ev) Δ {((AUC(y10[m].ravel(),arm10[m].ravel())-AUC(y10[m].ravel(),p510[m].ravel()))*1e5):+.1f}e-5 | pooled all Δ {((AUC(y,arm10.ravel())-AUC(y,p5))*1e5):+.1f}e-5")
    return res
rng=np.random.default_rng(184)
for D,gs,label in [(D_rep,np.linspace(0,1,51),"(A) gated REPLACEMENT (registered)"),(D_add,np.linspace(0,0.3,61),"(A') cold-only offset ADD")]:
    out10=np.zeros((E,10)); gsel={}
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f,sel); a=[AUC(y[ms],p5[ms]+g*D[ms]) for g in gs]; g=gs[int(np.argmax(a))]; gsel[sel]=g
        mc=np.isin(fe,conf); out10[mc]=(p5+g*D).reshape(-1,10)[mc]
    print(f"{label}: g on {{0,1}} {gsel[(0,1)]:.3f}, on {{2,3}} {gsel[(2,3)]:.3f}; in-sample best Δ at own g: " + ", ".join(f"{s}: {(AUC(y[np.isin(f,s)],p5[np.isin(f,s)]+gsel[s]*D[np.isin(f,s)])-AUC(y[np.isin(f,s)],p5[np.isin(f,s)]))*1e5:+.1f}e-5" for s in gsel))
    res=legs(out10,label+" confirm")
    # event-shuffle cost at the mean selected g: permute the delta column across cold events
    gm=np.mean(list(gsel.values()))
    if gm>0:
        D10=D.reshape(-1,10); ci=np.where(ce)[0]; costs=[]
        for r in range(3):
            perm=rng.permutation(ci); Ds=D10.copy(); Ds[ci]=D10[perm]
            costs.append((AUC(y,p5)-AUC(y,(p510+gm*Ds).ravel()))*1e5)
        net=res['std'].mean(); print(f"   leg 5: event-shuffle cost at g {gm:.3f}: {np.mean(costs):+.1f}e-5 (3 perms {np.round(costs,1)}); confirm net mean {net:+.1f}e-5 -> need >= {2*np.mean(costs):+.1f}: {'PASS' if net>=2*np.mean(costs) and net>0 else 'FAIL'}")
    for a,b in [(0,0),(1,2),(3,4),(5,20)]:
        m=(hl[evs]>=a)&(hl[evs]<=b); print(f"   h_len {a}-{b} share {m.mean():.3f} (cold share within {ce[m].mean():.2f}): Δ {((AUC(y10[m].ravel(),out10[m].ravel())-AUC(y10[m].ravel(),p510[m].ravel()))*1e5):+.2f}e-5")
# ---- D6
d6rows=need("dl/box5_d6_rows.npy","dec258b6"); y6=np.load("dl/box5_d6_y.npy").astype(int); w6=np.load("dl/wolf_w6b_d6.npy").astype(float)
n6=need("dl/R184_cold_d6.npy","60c83e65").astype(float).ravel(); c6=need("dl/R184_coldmask_d6.npy","8ea1676a").astype(bool); assert len(n6)==len(y6)==len(c6)
ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fresh=~np.isin(ev6,evs); c6e=c6.reshape(-1,10).all(1); assert (c6.reshape(-1,10).all(1)|(~c6.reshape(-1,10)).any(1)).all()
f6o=np.load("dl/box1_f24n_sig0_d6.npy").astype(float); X6=need("dl/box3_r171_X_d6.npy","0feebc2e").astype(float); WJ=json.load(open("dl/r170_final_weights.json")); wv=np.array(WJ["w_p5_control_all_c4"]); avail=~np.isnan(X6).any(0)
r102_6=need('dl/magpie_d6_r102.npy','90894ee8').astype(float).ravel(); r95_6=need('dl/box5_r95off_d6.npy','f7b82c80').astype(float).ravel()
bl=(X6[:,avail]*wv[avail]).sum(1)/wv[avail].sum(); pb=pr(bl)+0.07*f6o+0.02*r102_6+1.0*r95_6+0.034*w6
fr=np.repeat(fresh,10); print(f"(D6) {len(ev6)} events, fresh {fresh.sum()}, cold events {c6e.mean():.3f} (fresh cold {c6e[fresh].mean():.3f}); base AUC fresh {AUC(y6[fr],pb[fr]):.5f}; R184 alone fresh {AUC(y6[fr],n6[fr]):.5f}; within cold fresh rows R184 {AUC(y6[fr&c6],n6[fr&c6]):.5f} vs base {AUC(y6[fr&c6],pb[fr&c6]):.5f}")
z6=pr(n6); zs6,_=wstd(z6); ps6,s6=wstd(pb); D6_rep=(zs6-ps6)*np.repeat(s6,10)*c6; D6_add=z6*c6
f6=fold(ev6); y610=y6.reshape(-1,10); pb10=pb.reshape(-1,10)
for D,gs,label in [(D6_rep,np.linspace(0,1,51),"(D6) gated REPLACEMENT"),(D6_add,np.linspace(0,0.3,61),"(D6') cold-only ADD")]:
    out=np.zeros_like(pb10); gp={}
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f6,sel)&fresh; mr=np.repeat(ms,10); a=[AUC(y6[mr],pb[mr]+g*D[mr]) for g in gs]; g=gs[int(np.argmax(a))]; gp[sel]=g
        mc=np.isin(f6,conf); out[mc]=(pb10+g*D.reshape(-1,10))[mc]
    per=[AUC(y610[(f6==h)&fresh].ravel(),out[(f6==h)&fresh].ravel())-AUC(y610[(f6==h)&fresh].ravel(),pb10[(f6==h)&fresh].ravel()) for h in range(4)]
    P6=[boot(lambda s: AUC(y610[s].ravel(),out[s].ravel())-AUC(y610[s].ravel(),pb10[s].ravel()),(f6==h)&fresh,seed=10+h) for h in range(4)]
    m=fresh; mc_=fresh&c6e
    print(f"{label} fresh, g {gp[(0,1)]:.3f}/{gp[(2,3)]:.3f}: per half e-5 {np.round(np.array(per)*1e5,1)} | pooled Δ {((AUC(y610[m].ravel(),out[m].ravel())-AUC(y610[m].ravel(),pb10[m].ravel()))*1e5):+.2f}e-5 | cold-slice Δ {((AUC(y610[mc_].ravel(),out[mc_].ravel())-AUC(y610[mc_].ravel(),pb10[mc_].ravel()))*1e5):+.1f}e-5 | boot P {np.round(P6,2)}")
    # fixed-g transfer at the val-selected g's (declared read: d6 at val's g)
ne=need("dl/R184_cold_ev.npy","9dfba759"); cev=need("dl/R184_coldmask_ev.npy","5cda4fff"); print(f"(EV) ev column {len(ne)} rows finite {np.isfinite(ne).all()}, range ({ne.min():.4f},{ne.max():.4f}), cold frac {cev.mean():.3f}")
print("== end R184")
