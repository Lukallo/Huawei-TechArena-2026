import numpy as np
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/93630c4e-03df-5123-bdc0-719cecb22412/scratchpad/dl2/'
y=np.load(D+'box_pool.npz')['y_va'].astype(np.int8); n=len(y)
p5=np.load(D+'box2_PROBE_P5_va.npy'); p9=np.load(D+'box2_PROBE_P9_va.npy').astype(float)
dw=np.load(D+'vincent_delayw_va.npy'); aw=np.load(D+'butch_actw4d_fine_va.npy')
def auc(s,w=None):
    o=np.argsort(s,kind='stable'); yy=y[o]; ww=np.ones(n) if w is None else w[o]
    wpos=ww*yy; wneg=ww*(1-yy); cneg=np.cumsum(wneg)-wneg
    return (wpos*cneg).sum()/(wpos.sum()*wneg.sum())
def std_w(c):
    lo,hi=np.percentile(c,[0.1,99.9]); c=np.clip(c,lo,hi); return (c-c.mean())/c.std()
Z={'limp':std_w(np.load(D+'box1c_gA_i_limp_x_i_ctr_W_va.npy').astype(float)),'anti10':std_w(np.load(D+'box1c_anti10_add_va.npy').astype(float)),'cdm':std_w(np.load(D+'jules_cdm_va.npy').astype(float))}
g={'limp':.01625,'anti10':.01875,'cdm':-.0125}
L1=np.load(D+'box4_L1_va.npy').astype(float); J6=np.load(D+'box1_j6n16_va.npy').astype(float)
A5=auc(p5); A5d=auc(p5,dw); A5a=auc(p5,aw)
def arm(l1,cdm,anti=0.8,limp=0.45,j6=0.0):
    return p5 + l1*0.4*L1 + cdm*g['cdm']*Z['cdm'] + anti*g['anti10']*Z['anti10'] + limp*g['limp']*Z['limp'] + j6*0.025*J6
rng=np.random.default_rng(1)
def shuf(c):
    cb=c.reshape(-1,10).copy(); return cb[rng.permutation(cb.shape[0])].ravel()
# val cost of each arm direction (3 event-shuffle reps of the whole increment)
print('val numbers (e-6 vs P5): std / delay-w / activity-w, event-shuffle cost (3 reps mean), gross')
rows=[]
for l1 in (1.0,1.2):
    for cdm in (1.0,1.5):
        for j6 in (0.0,-0.5):
            v=arm(l1,cdm,j6=j6); inc=v-p5
            costs=[(auc(p5+shuf(inc))-A5)*1e6 for _ in range(3)]
            net=(auc(v)-A5)*1e6
            print(f'  L1 {l1} cdm {cdm} anti .8 limp .45 J6 {j6:+.1f}: net {net:+6.1f} / {(auc(v,dw)-A5d)*1e6:+6.1f} / {(auc(v,aw)-A5a)*1e6:+6.1f}   cost {np.mean(costs):+6.1f} (sd {np.std(costs):.1f})  gross {net-np.mean(costs):+6.1f}')
# public prediction from tyler's per-component eval info I_k (f_d6*gross) and costs c_k (shuffle), additive (within corr<=0.02); anti-J6: a_pub -31 (c 17) or -13 (c 35)
I={'L1':62,'cdm':34,'anti10':15,'limp':20}; C={'L1':25,'cdm':10,'anti10':9,'limp':22}
print('\npublic prediction vs P5 (e-6): info = Σ s_k I_k, cost = Σ s_k^2 c_k; RAY = +37; scaled = I_k × 180/131 (public-anchored bundle info)')
for l1 in (1.0,1.2):
    for cdm in (1.0,1.5):
        s={'L1':l1,'cdm':cdm,'anti10':0.8,'limp':0.45}
        info=sum(s[k]*I[k] for k in s); cost=sum(s[k]**2*C[k] for k in s)
        f=info-cost; f2=info*180/131-cost
        aj=[(-31*0.5-17*0.25),(-13*0.5-35*0.25)]  # anti-J6 at s=-0.5: a*s - c*s^2 with s=-0.5 -> +15.5-4.25 ; +6.5-8.75
        aj=[31*0.5-17*0.25, 13*0.5-35*0.25]
        print(f'  L1 {l1} cdm {cdm}: info {info:5.0f} cost {cost:4.0f} -> {f:+5.0f} ({f-37:+.0f} over RAY) | scaled {f2:+5.0f} ({f2-37:+.0f}) | + anti-J6 half: {f+aj[0]:+5.0f}..{f+aj[1]:+5.0f} (scaled {f2+aj[0]:+.0f}..{f2+aj[1]:+.0f})')
