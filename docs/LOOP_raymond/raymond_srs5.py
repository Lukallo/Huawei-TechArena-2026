import numpy as np
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/93630c4e-03df-5123-bdc0-719cecb22412/scratchpad/dl2/'
y=np.load(D+'box_pool.npz')['y_va'].astype(np.int8); n=len(y)
dw=np.load(D+'vincent_delayw_va.npy'); aw=np.load(D+'butch_actw4d_fine_va.npy')
def auc(s,w=None,m=None):
    if m is not None: s=s[m]; yy=y[m]; ww=np.ones(m.sum()) if w is None else w[m]
    else: yy=y; ww=np.ones(n) if w is None else w
    o=np.argsort(s,kind='stable'); yy=yy[o]; ww=ww[o]; wpos=ww*yy; wneg=ww*(1-yy); cneg=np.cumsum(wneg)-wneg; return (wpos*cneg).sum()/(wpos.sum()*wneg.sum())
def stdw(va,other=None):
    lo,hi=np.percentile(va,[0.1,99.9]); v=np.clip(va,lo,hi); x=v if other is None else np.clip(other,lo,hi); return (x-v.mean())/v.std()
W=lambda c:(c.reshape(-1,10)-c.reshape(-1,10).mean(1,keepdims=True)).ravel()
p5=np.load(D+'box2_PROBE_P5_va.npy')
comp={'L1':('box4_L1_va.npy',0.44,True),'cdm':('jules_cdm_va.npy',-0.015625,False),'anti10':('box1c_anti10_add_va.npy',0.015,False),'limp':('box1c_gA_i_limp_x_i_ctr_W_va.npy',0.0073125,False)}
inc=np.zeros(n)
for k,(f,g,raw) in comp.items():
    c=np.load(D+f).astype(float); inc+=g*(c if raw else stdw(c))
J6=np.load(D+'box1_j6n16_va.npy').astype(float); J6=W(J6); J6/=J6.std()
Lva=np.load(D+'l22/data/r8/d6/lev2_L22B30_va.npy').astype(float); zL=stdw(Lva)
Sva=np.load(D+'srs5/data/r8/d6/lev3/lev3_SRS5_va.npy').astype(float); zS=stdw(Sva)
Cva=None
B=p5+1.25*inc-0.5*0.025*J6; BL=B+0.010*zL; ray=p5+0.4*(np.load(D+'box2_PROBE_P9_va.npy').astype(float)-p5)
print(f'val AUC: P5 {auc(p5):.6f} RAY {auc(ray):.6f} B {auc(B):.6f} ({(auc(B)-auc(p5))*1e6:+.0f}) B+L22 {auc(BL):.6f} ({(auc(BL)-auc(B))*1e6:+.1f} for L22@.010 on B)')
print(f'SRS5 column: within sd {W(zS).std():.3f}, between share {1-W(zS).var()/zS.var():.2f}; corr(SRS5, L22) full {np.corrcoef(zS,zL)[0,1]:+.3f} within {np.corrcoef(W(zS),W(zL))[0,1]:+.3f}; corr with P5 within {np.corrcoef(W(zS),W(p5))[0,1]:+.3f}; with P11c inc {np.corrcoef(W(zS),W(inc))[0,1]:+.3f}; with J6 {np.corrcoef(W(zS),J6)[0,1]:+.3f}')
rng=np.random.default_rng(3)
def read(base,col,gs,label,reps=3):
    b0,bd,ba=auc(base),auc(base,dw),auc(base,aw); print(label)
    for g in gs:
        net=(auc(base+g*col)-b0)*1e6; nd=(auc(base+g*col,dw)-bd)*1e6; na=(auc(base+g*col,aw)-ba)*1e6
        costs=[(auc(base+g*col.reshape(-1,10)[rng.permutation(n//10)].ravel())-b0)*1e6 for _ in range(reps)]
        print(f'   g {g:.4f}: net {net:+6.1f} / dw {nd:+6.1f} / aw {na:+6.1f}  cost {np.mean(costs):+6.1f}  gross {net-np.mean(costs):+6.1f}  leg5 {"PASS" if net>=2*abs(np.mean(costs)) else "FAIL"}')
read(B,zS,[0.005,0.010,0.015,0.020],'SRS5 as SWAP for L22 (on B, no L22):')
read(BL,zS,[0.005,0.010,0.015],'SRS5 as ADD on top of B+L22:')
read(ray,zS,[0.010],'SRS5 on RAY g .010 (compare L22 on RAY: +31 net / cost -10):')
# d6: base = P5-like d6 base + 1.25*inc_d6 - 0.5*.025*J6_d6 + .010*zL_d6 ; SRS5 d6 add/swap
yd=np.load(D+'box5_d6_y.npy').astype(np.int8); fresh=np.load(D+'d6_fresh.npy'); bd6=np.load(D+'d6_base.npy'); nd6=len(yd)
def aucd(s):
    s=s[fresh]; yy=yd[fresh]; o=np.argsort(s,kind='stable'); yy=yy[o]; neg=1-yy; cneg=np.cumsum(neg)-neg; return (yy*cneg).sum()/(yy.sum()*neg.sum())
compd={'L1':('box4_L1_d6.npy','box4_L1_va.npy',0.44,True),'cdm':('jules_cdm_meansim_d6.npy','jules_cdm_va.npy',-0.015625,False),'anti10':('box1c_anti10_add_d6.npy','box1c_anti10_add_va.npy',0.015,False),'limp':('box1c_gA_i_limp_x_i_ctr_W_d6.npy','box1c_gA_i_limp_x_i_ctr_W_va.npy',0.0073125,False)}
incd=np.zeros(nd6)
for k,(fd,fv,g,raw) in compd.items():
    c=np.load(D+fd).astype(float); incd+=g*(c if raw else stdw(np.load(D+fv).astype(float),c))
J6d=np.load(D+'box1_j6n16_d6.npy').astype(float); J6d=(J6d.reshape(-1,10)-J6d.reshape(-1,10).mean(1,keepdims=True)).ravel(); J6d/=J6d.std()
zLd=stdw(Lva,np.load(D+'l22/data/r8/d6/lev2_L22B30_d6.npy').astype(float)); zSd=stdw(Sva,np.load(D+'srs5/data/r8/d6/lev3/lev3_SRS5_d6.npy').astype(float))
Bd=bd6+1.25*incd-0.5*0.025*J6d; BLd=Bd+0.010*zLd
print(f'd6 fresh AUC: base {aucd(bd6):.6f} B {aucd(Bd):.6f} ({(aucd(Bd)-aucd(bd6))*1e6:+.0f}) B+L22 {aucd(BLd):.6f} ({(aucd(BLd)-aucd(Bd))*1e6:+.1f} for L22@.010)')
for lab,base in [('SRS5 SWAP for L22 on B (d6)',Bd),('SRS5 ADD on B+L22 (d6)',BLd)]:
    b0=aucd(base); print(lab, ' '.join(f'g {g}: {(aucd(base+g*zSd)-b0)*1e6:+.0f}' for g in (0.005,0.010,0.015,0.020)))
rd=np.random.default_rng(4); costs=[(aucd(BLd+0.010*zSd.reshape(-1,10)[rd.permutation(nd6//10)].ravel())-aucd(BLd))*1e6 for _ in range(3)]; print(f'   d6 shuffle cost of SRS5 g .010 on B+L22: {np.mean(costs):+.1f}')
