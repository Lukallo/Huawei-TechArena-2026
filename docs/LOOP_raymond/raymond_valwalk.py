import numpy as np
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/93630c4e-03df-5123-bdc0-719cecb22412/scratchpad/dl2/'
y=np.load(D+'box_pool.npz')['y_va'].astype(np.int8); n=len(y)
p5=np.load(D+'box2_PROBE_P5_va.npy'); p7=np.load(D+'box2_PROBE_P7_va.npy').astype(float); p9=np.load(D+'box2_PROBE_P9_va.npy').astype(float)
off5=np.load(D+'box3_P5_off_va.npy'); off7=np.load(D+'box3_P7_off_va.npy').astype(float)
dw=np.load(D+'vincent_delayw_va.npy'); aw=np.load(D+'butch_actw4d_fine_va.npy')
def auc(s,w=None):
    o=np.argsort(s,kind='stable'); ss=s[o]; yy=y[o]; ww=np.ones(n) if w is None else w[o]
    # weighted Mann-Whitney with ties handled by averaging (ties rare)
    wpos=ww*yy; wneg=ww*(1-yy)
    cneg=np.cumsum(wneg)-wneg  # weight of negatives strictly below
    # tie groups
    _,inv,cnt=np.unique(ss,return_inverse=True,return_counts=True)
    if cnt.max()>1:
        tn=np.bincount(inv,weights=wneg); below=np.concatenate([[0],np.cumsum(tn)[:-1]])
        cneg=(below+0.5*tn)[inv]
    return (wpos*cneg).sum()/(wpos.sum()*wneg.sum())
A5=auc(p5); print(f'AUC P5_va {A5:.6f}; P7-P5 {(auc(p7)-A5)*1e6:+.1f}e-6; P9-P5 {(auc(p9)-A5)*1e6:+.1f}e-6 (posted +252 / +304)')
cols={'gA5':'box1c_gA5comp_dm_va.npy','tb14':'box2_gE_tb14max_va.npy','limp':'box1c_gA_i_limp_x_i_ctr_W_va.npy','anti10':'box1c_anti10_add_va.npy','cdm':'jules_cdm_va.npy'}
g={'gA5':.0375,'tb14':.0175,'limp':.01625,'anti10':.01875,'cdm':-.0125}
def std_w(c):
    lo,hi=np.percentile(c,[0.1,99.9]); c=np.clip(c,lo,hi); return (c-c.mean())/c.std()
Zc={k:std_w(np.load(D+v).astype(float)) for k,v in cols.items()}
L1=np.load(D+'box4_L1_va.npy').astype(float); J6=np.load(D+'box1_j6n16_va.npy').astype(float)
diff=off7-off5
X=np.stack([Zc[k] for k in g],1); beta,res,_,_=np.linalg.lstsq(X,diff,rcond=None)
rec=X@np.array([g[k] for k in g]); print('P7_off-P5_off: lstsq g =',dict(zip(g,np.round(beta,5))),' max|diff - Σg·z| =',np.abs(diff-rec).max().round(6), ' corr',np.corrcoef(diff,rec)[0,1].round(6))
print('P9 - P7 vs 0.4*L1: max|d| =',np.abs((p9-p7)-0.4*L1).max().round(6), '; P7 - P5 vs off diff max|d|', np.abs((p7-p5)-diff).max().round(6))
base=p5
def walk(s):  # s: dict scale per component (1 = shipped g), plus L1 scale
    out=base.copy()
    for k in g: out+=s.get(k,0)*g[k]*Zc[k]
    out+=s.get('L1',0)*0.4*L1
    return out
def report(name,s):
    v=walk(s); print(f'{name:48s} std {(auc(v)-A5)*1e6:+7.1f}  delayw {(auc(v,dw)-auc(p5,dw))*1e6:+7.1f}  actw {(auc(v,aw)-auc(p5,aw))*1e6:+7.1f}  (e-6 vs P5)')
report('P9 rebuilt (all 1, L1 1)',{'gA5':1,'tb14':1,'limp':1,'anti10':1,'cdm':1,'L1':1})
report('RAY val analogue (all 0.4)',{k:0.4 for k in ['gA5','tb14','limp','anti10','cdm','L1']})
report('tyler walk A: L1 1.0 cdm 1.0 anti10 .8 limp .45',{'L1':1.0,'cdm':1.0,'anti10':0.8,'limp':0.45})
report('tyler walk B: L1 1.2 cdm 1.5 anti10 .8 limp .45',{'L1':1.2,'cdm':1.5,'anti10':0.8,'limp':0.45})
report('walk C: L1 1.0 cdm 1.0 (only the two best f_d6)',{'L1':1.0,'cdm':1.0})
report('walk D: L1 1.0 cdm 1.0 anti10 .8 limp .45 gA5 .4 tb14 .4',{'L1':1.0,'cdm':1.0,'anti10':0.8,'limp':0.45,'gA5':0.4,'tb14':0.4})
# curvature along walk A direction: f(s)
print('val curve along walk A direction (s = 0.5,1,1.5,2):', [f'{(auc(walk({k:v*s for k,v in {"L1":1.0,"cdm":1.0,"anti10":0.8,"limp":0.45}.items()}))-A5)*1e6:+.1f}' for s in (0.5,1,1.5,2)])
# singles at shipped g (in-sample) and event-shuffle cost (1 rep) for calibration vs tyler
rng=np.random.default_rng(0)
def ev_shuffle(c):
    cb=c.reshape(-1,10).copy(); perm=rng.permutation(cb.shape[0]); return cb[perm].ravel()
for k in g:
    net=(auc(p5+g[k]*Zc[k])-A5)*1e6; cost=(auc(p5+g[k]*ev_shuffle(Zc[k]))-A5)*1e6; print(f'single {k:7s} g {g[k]:+.5f}: net {net:+6.1f}  event-shuffle cost {cost:+6.1f}  gross {net-cost:+6.1f}')
net=(auc(p5+0.4*L1)-A5)*1e6; cost=(auc(p5+0.4*ev_shuffle(L1))-A5)*1e6; print(f'single L1      g 0.4 raw : net {net:+6.1f}  cost {cost:+6.1f}  gross {net-cost:+6.1f}')
net=(auc(p5+0.025*J6)-A5)*1e6; print(f'single J6 g .025: net {net:+6.1f}; anti-J6 -0.5*.025: {(auc(p5-0.0125*J6)-A5)*1e6:+6.1f}')
# within-event corr among component z's and L1, J6
W=lambda c:(c.reshape(-1,10)-c.reshape(-1,10).mean(1,keepdims=True)).ravel()
names=list(g)+['L1','J6']; M=np.corrcoef([W(Zc[k]) for k in g]+[W(L1),W(J6)]); print('within-event corr:',names); print(np.round(M,2))
