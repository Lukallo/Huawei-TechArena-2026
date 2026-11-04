import sys; sys.path.insert(0,'box'); import numpy as np
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
y=np.load('vin/dl/box5_d6_y.npy').astype(int); N=len(y); E=N//10; r=np.random.default_rng(0); SPL=[]
for _ in range(2):
    h=np.repeat(r.random(E)<0.5,10); SPL+=[h,~h]
L=lambda p: np.load(p).astype(float).ravel()
def z(a): a=(a-a.mean())/a.std(); lo,hi=np.percentile(a,[0.1,99.9]); return np.clip(a,lo,hi)
b=G.pr(L('vin/dl/box5_d6_base_va.npy'))
f24=z(L('vin/dl/magpie_d6_f24.npy')); jb=z(L('vin/dl/magpie_d6_jb015bu03.npy')); r102=z(L('vin/dl/magpie_d6_r102.npy')); w6=z(L('vin/dl/wolf_w6b_d6.npy'))
rest={'gA5':(0.0375,z(L('vin/dl/box1c_gA5comp_dm_d6.npy'))),'tb14max':(0.0175,z(L('vin/dl/box2_tb14max_d6.npy'))),'limpctr':(0.01625,z(L('vin/dl/box1c_gA_i_limp_x_i_ctr_W_d6.npy'))),
      'anti10':(0.01875,z(L('vin/dl/box1c_anti10_add_d6.npy'))),'cdm':(-0.0125,z(L('vin/dl/jules_cdm_meansim_d6.npy')))}
GR=[0,0.03,0.06,0.09,0.12,0.15,0.18,0.22,0.27]
def fitA(tr,post):   # A arm: base + g1*post + g2*r102 + g3*w6b, coordinate ascent on train half
    g=[0.1,0.02,0.03]; X=[post,r102,w6]
    for _ in range(2):
        for j in range(3):
            g[j]=max(GR,key=lambda v: AUC(y[tr],b[tr]+sum((v if i==j else g[i])*X[i][tr] for i in range(3))))
    return b+sum(g[i]*X[i] for i in range(3)), g
R=sum(g*c for g,c in rest.values())
out={}
for k,tr in enumerate(SPL):
    te=~tr; A,gA=fitA(tr,f24); As,gS=fitA(tr,jb)
    ref=AUC(y[te],A[te])
    row={'A(f24)+rest':AUC(y[te],(A+R)[te])-ref,'swap: A(jb015)':AUC(y[te],As[te])-ref,'A(jb015)+rest':AUC(y[te],(As+R)[te])-ref}
    for kk,(g,c) in rest.items(): row[f'A(f24)+rest-{kk}']=AUC(y[te],(A+R-g*c)[te])-ref
    for kk,v in row.items(): out.setdefault(kk,[]).append(v)
    print('half',k,'A g (f24,R102,W6b)',gA,'| swap-arm g',gS,flush=True)
for kk,v in out.items(): v=np.array(v); print('%-22s vs A(f24): halves [%s]e-6 sel %+.6f conf %+.6f all %+.6f'%(kk,' '.join('%.0f'%(x*1e6) for x in v),v[:2].mean(),v[2:].mean(),v.mean()))
o2=[]
for k,tr in enumerate(SPL):
    te=~tr; A,gA=fitA(tr,f24); s=A+R-0.5*rest['gA5'][0]*rest['gA5'][1]; o2.append(AUC(y[te],s[te])-AUC(y[te],A[te]))
o2=np.array(o2); print('A(f24)+rest, gA5 half   vs A(f24): halves [%s]e-6 all %+.6f'%(' '.join('%.0f'%(x*1e6) for x in o2),o2.mean()))
