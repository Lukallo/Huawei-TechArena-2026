"""tyler's independent 4-leg read for a new member on P5 (fresh harness, not box3's).
  NAME=x VA=path[@md5] D6=path[@md5] [NP=4] python tyler_gate.py
Legs: (A) offset-ADD g*z(probit-rank(new)) on box2_PROBE_P5_va, g on select halves {0,1}/{2,3}, read on the other two;
      (B) Caruana-48 refit over P5's 29 member columns (box3_r170_X_c4, probit-rank) +/- new, blend -> probit(rank)+resid,
          resid = P5_va - probit(rank(Caruana-48 of the 29 on all C4)) (holds P5's R/J/offset part fixed);
      both on standard, delay-weighted (0cdf0336) and activity-weighted (bd621b61) val, per-half event bootstrap P;
      per-delay-bin table for (A); (D6) offset-ADD on probit(box5_d6_base)+0.034*W6b_d6, fresh d6 events only (not in C4 pool)."""
import sys, os, hashlib, json, multiprocessing as mp; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
md5=lambda p: hashlib.md5(open(p,"rb").read()).hexdigest()[:8]
def pinned(s):
    p,_,want=s.partition("@"); got=md5(p); assert not want or got==want, f"{p} md5 {got}!={want}"; return p,got
NAME=os.environ["NAME"]; vap,vamd=pinned(os.environ["VA"]); d6p,d6md=pinned(os.environ["D6"]) if os.environ.get("D6") else (None,None)
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows]; evs=ev.reshape(-1,10)[:,0]; N=len(y); E=N//10
p5=np.load("dl/box2_PROBE_P5_va.npy").astype(float); new=np.load(vap).astype(float).ravel(); assert len(new)==N and np.isfinite(new).all()
X=np.load("dl/box3_r170_X_c4.npy").astype(float); C4=C0+4*86400
f=fold(ev); fe=fold(evs); d=(e_ts[evs]-C4)/3600
wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy"); assert md5("dl/vincent_delayw_va.npy")=="0cdf0336" and md5("dl/butch_actw4d_fine_va.npy")=="bd621b61"
pr=lambda x: norm.ppf(rankdata(x)/(len(x)+1))
znew=pr(new)
print(f"== tyler read: {NAME} va {vamd} | alone AUC {AUC(y,new):.5f} | corr(z, P5) {np.corrcoef(znew,p5)[0,1]:.4f} | max |corr| to a member {max(abs(np.corrcoef(znew,pr(X[:,k]))[0,1]) for k in range(X.shape[1])):.4f}",flush=True)
def boot(delta_fn,mask_ev,B=400,seed=0):
    rng=np.random.default_rng(seed); idx=np.where(mask_ev)[0]; out=[]
    for _ in range(B):
        s=rng.choice(idx,len(idx)); out.append(delta_fn(s))
    out=np.array(out); return (out>0).mean()
y10=y.reshape(-1,10)
def legs(base10,arm10,label):
    # base10/arm10: (E,10) scores; report confirm deltas per half, weighted versions, bootstrap P
    res={}
    for tag,w in [("std",None),("delayw",wd),("actw",wa)]:
        per=[]
        for h in range(4):
            m=fe==h; yy=y10[m].ravel(); ww=None if w is None else w.reshape(-1,10)[m].ravel()
            per.append(AUC(yy,arm10[m].ravel(),sample_weight=ww)-AUC(yy,base10[m].ravel(),sample_weight=ww))
        res[tag]=per
    P=[boot(lambda s: AUC(y10[s].ravel(),arm10[s].ravel())-AUC(y10[s].ravel(),base10[s].ravel()), fe==h, B=300, seed=h) for h in range(4)]
    print(f"{label}: std per half e-5 {np.round(np.array(res['std'])*1e5,1)} | delayw {np.round(np.array(res['delayw'])*1e5,1)} | actw {np.round(np.array(res['actw'])*1e5,1)} | boot P per half {np.round(P,2)}",flush=True)
    return res
if os.environ.get('D6ONLY'):
    pass
# ---- (A) offset ADD
D6ONLY=bool(os.environ.get('D6ONLY'))
if not D6ONLY:
    gs=np.linspace(0,0.2,41); out10=np.zeros((E,10)); gsel={}
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f,sel); a=[AUC(y[ms],p5[ms]+g*znew[ms]) for g in gs]; g=gs[int(np.argmax(a))]; gsel[sel]=g
        mc=np.isin(fe,conf); out10[mc]=(p5+g*znew).reshape(-1,10)[mc]
    print(f"(A) offset-ADD: g picked on {{0,1}} {gsel[(0,1)]:.4f}, on {{2,3}} {gsel[(2,3)]:.4f}  (each half scored with the g from the OTHER pair)")
    resA=legs(p5.reshape(-1,10),out10,"(A) offset-ADD confirm")
    for a,b in [(0,8),(8,15.4),(15.4,31.5),(31.5,68.8),(68.8,200)]:
        m=(d>=a)&(d<b); print(f"   delay {a:5.1f}-{b:5.1f}h share {m.mean():.3f}: Δ {((AUC(y10[m].ravel(),out10[m].ravel())-AUC(y10[m].ravel(),p5.reshape(-1,10)[m].ravel()))*1e5):+.2f}e-5")
    for a,b in [(0,4),(5,12),(13,19),(20,20)]:
        m=(hl[evs]>=a)&(hl[evs]<=b); print(f"   h_len {a}-{b} share {m.mean():.3f}: Δ {((AUC(y10[m].ravel(),out10[m].ravel())-AUC(y10[m].ravel(),p5.reshape(-1,10)[m].ravel()))*1e5):+.2f}e-5")
    # ---- (B) Caruana refit
    if os.environ.get('AONLY'): raise SystemExit(print('(B) skipped (AONLY)'))
    NB=np.load('dl/box3_P5_nonblend_va.npy').astype(float).ravel(); assert md5('dl/box3_P5_nonblend_va.npy')=='0b9b8168'
    rn=lambda c: rankdata(c)/N
    XP=np.column_stack([rn(X[:,k]) for k in range(X.shape[1])]); X30=np.column_stack([XP,rn(new)])   # exact P5 form: rank/N member columns, blend, probit(rank) + non-blend term
    def caruana(Xm,yy,steps=48):
        cnt=np.zeros(Xm.shape[1]); cur=np.zeros(len(yy))
        for t in range(steps):
            k=max(range(Xm.shape[1]),key=lambda k: AUC(yy,(cur*t+Xm[:,k])/(t+1))); cnt[k]+=1; cur=(cur*t+Xm[:,k])/(t+1)
        return cnt
    def job(args):
        h,arm=args; Xm=XP if arm==29 else X30; tr=np.ones(N,bool) if h==4 else np.isin(f,[(0,1),(2,3)][h])  # h: 0 -> train {0,1}; 1 -> train {2,3}; 4 -> all
        return args, caruana(Xm[tr],y[tr])
    jobs=[(h,a) for h in (0,1,4) for a in (29,30)]
    with mp.get_context("fork").Pool(min(len(jobs),int(os.environ.get("NP",4)))) as P: W=dict(P.map(job,jobs,chunksize=1))
    blend=lambda Xm,w: Xm@(w/w.sum())
    resid=NB; print(f"(B) exact P5 form (rank/N members + box3_P5_nonblend); new member's Caruana count: train{{0,1}} {W[(0,30)][-1]:.0f}/48, train{{2,3}} {W[(1,30)][-1]:.0f}/48, all {W[(4,30)][-1]:.0f}/48")
    base10=np.zeros((E,10)); arm10=np.zeros((E,10))
    for h,conf in [(0,(2,3)),(1,(0,1))]:
        mc=np.isin(fe,conf); base10[mc]=(pr(blend(XP,W[(h,29)]))+resid).reshape(-1,10)[mc]; arm10[mc]=(pr(blend(X30,W[(h,30)]))+resid).reshape(-1,10)[mc]
    wP=np.array(json.load(open('dl/r170_final_weights.json'))['w_p5_control_all_c4']); print(f"   control (per-half Caruana refit) AUC {AUC(y,base10.ravel()):.5f}; P5's shipped counts + nonblend {AUC(y,pr(blend(XP,wP))+NB):.6f} vs P5 {AUC(y,p5):.6f}")
    legs(base10,arm10,"(B) Caruana-refit ADD confirm")
# ---- (D6)
if d6p:
    d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); b6=np.load("dl/box5_d6_base_va.npy").astype(float); w6=np.load("dl/wolf_w6b_d6.npy").astype(float)
    n6=np.load(d6p).astype(float).ravel(); assert len(n6)==len(y6)
    ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fresh=~np.isin(ev6,evs); print(f"(D6) {len(ev6)} d6 events, fresh (not in C4 pool) {fresh.sum()}; new d6 alone AUC {AUC(y6,n6):.5f}")
    f6o=np.load("dl/box1_f24n_sig0_d6.npy").astype(float)
    # P5-like C6 base: box3_r171_X_d6 (0feebc2e; rank/N within d6, NaN = held) blended with P5's own Caruana counts (r170_final_weights.json w_p5_control_all_c4) renormalised over the 18 available, + 0.07 f24 + 0.034 W6b (no R102 / r95 d6 columns here)
    X6=np.load("dl/box3_r171_X_d6.npy").astype(float); WJ=json.load(open("dl/r170_final_weights.json")); wv=np.array(WJ["w_p5_control_all_c4"]); avail=~np.isnan(X6).any(0)
    print(f"(D6) P5-like base: {avail.sum()} of 29 members available at C6, weight covered {wv[avail].sum()/wv.sum():.3f}")
    r102_6=np.load('dl/magpie_d6_r102.npy').astype(float).ravel(); r95_6=np.load('dl/box5_r95off_d6.npy').astype(float).ravel(); assert md5('dl/magpie_d6_r102.npy')=='90894ee8' and md5('dl/box5_r95off_d6.npy')=='f7b82c80'
    bl=(X6[:,avail]*wv[avail]).sum(1)/wv[avail].sum(); pb=pr(bl)+0.07*f6o+0.02*r102_6+1.0*r95_6+0.034*w6
    pb_old=norm.ppf(np.clip(b6,1e-6,1-1e-6))+0.07*f6o+0.034*w6
    print(f"(D6) base AUC on fresh events: P5-like {AUC(y6[np.repeat(~np.isin(r_ev[d6rows].reshape(-1,10)[:,0],evs),10)],pb[np.repeat(~np.isin(r_ev[d6rows].reshape(-1,10)[:,0],evs),10)]):.5f} vs 5-family {AUC(y6[np.repeat(~np.isin(r_ev[d6rows].reshape(-1,10)[:,0],evs),10)],pb_old[np.repeat(~np.isin(r_ev[d6rows].reshape(-1,10)[:,0],evs),10)]):.5f}"); z6=pr(n6); f6=fold(ev6); y610=y6.reshape(-1,10); pb10=pb.reshape(-1,10); z610=z6.reshape(-1,10)
    gs6=np.linspace(0,0.2,41); out=np.zeros_like(pb10); gp={}
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f6,sel)&fresh; mr=np.repeat(ms,10); a=[AUC(y6[mr],pb[mr]+g*z6[mr]) for g in gs6]; g=gs6[int(np.argmax(a))]; gp[sel]=g
        mc=np.isin(f6,conf); out[mc]=(pb10+g*z610)[mc]
    per=[AUC(y610[(f6==h)&fresh].ravel(),out[(f6==h)&fresh].ravel())-AUC(y610[(f6==h)&fresh].ravel(),pb10[(f6==h)&fresh].ravel()) for h in range(4)]
    P6=[boot(lambda s: AUC(y610[s].ravel(),out[s].ravel())-AUC(y610[s].ravel(),pb10[s].ravel()),(f6==h)&fresh,B=300,seed=10+h) for h in range(4)]
    allm=fresh; print(f"(D6) offset-ADD on P5-like C6 base + f24 .07 + R102 .02 + r95off + W6b .034, fresh events, g {gp[(0,1)]:.3f}/{gp[(2,3)]:.3f}: per half e-5 {np.round(np.array(per)*1e5,1)} | pooled Δ {((AUC(y610[allm].ravel(),out[allm].ravel())-AUC(y610[allm].ravel(),pb10[allm].ravel()))*1e5):+.2f}e-5 | boot P per half {np.round(P6,2)}")
    d6d=(e_ts[ev6]-(C0+6*86400))/3600
    for a,b in [(0,8),(8,24),(24,200)]:
        m=fresh&(d6d>=a)&(d6d<b)
        if m.sum()<50: continue
        print(f"   d6 delay {a}-{b}h share {m.mean():.3f}: Δ {((AUC(y610[m].ravel(),out[m].ravel())-AUC(y610[m].ravel(),pb10[m].ravel()))*1e5):+.2f}e-5")
print("== end",NAME)
