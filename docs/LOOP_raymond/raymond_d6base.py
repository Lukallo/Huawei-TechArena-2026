import numpy as np, json
from scipy.stats import norm, rankdata
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/93630c4e-03df-5123-bdc0-719cecb22412/scratchpad/dl2/'
J=json.load(open('/home/user/Huawei-TechArena-2026/box/work/r170/r170_final_weights.json'))
names=J['names']; w=np.array(J['w_p5_control_all_c4'],float)
X=np.load(D+'box3_r171_X_d6.npy'); cols=json.load(open(D+'box3_r171_X_d6_columns.json'))['columns']; assert cols==names, (cols[:3],names[:3])
y=np.load(D+'box5_d6_y.npy').astype(np.int8); rows=np.load(D+'box5_d6_rows.npy'); n=len(y); assert X.shape==(n,29)
avail=~np.isnan(X[0]); print('members available at C6:',avail.sum(),'weight share',w[avail].sum()/w.sum())
blend=(X[:,avail]*w[avail]).sum(1)/w[avail].sum()
pr=lambda v: norm.ppf((rankdata(v)-0.5)/len(v))
def z(v): v=v.astype(float); return (v-v.mean())/v.std()
f24=z(np.load(D+'magpie_d6_f24.npy')); r102=z(np.load(D+'magpie_d6_r102.npy')); w6b=z(np.load(D+'wolf_w6b_d6.npy')); r95=np.load(D+'box5_r95off_d6.npy').astype(float)
base=pr(blend)+0.07*f24+0.02*r102+r95+0.034*w6b
tr=np.load(D+'data/data/train.npz'); r_ev=tr['r_ev']; pool=np.load(D+'box_pool.npz')['va_rowidx']
d6_ev=r_ev[rows]; c4_ev=set(r_ev[pool].tolist()); fresh=np.array([e not in c4_ev for e in d6_ev]); print('d6 events',n//10,'fresh events',fresh.sum()//10,'(expect 31,165)')
def auc(s,m):
    s=s[m]; yy=y[m]; o=np.argsort(s,kind='stable'); yy=yy[o]; neg=1-yy; cneg=np.cumsum(neg)-neg; return (yy*cneg).sum()/(yy.sum()*neg.sum())
print(f'P5-like d6 base: fresh AUC {auc(base,fresh):.6f} (box3/angel 0.844194), all-d6 {auc(base,np.ones(n,bool)):.6f}')
np.save(D+'d6_base.npy',base); np.save(D+'d6_fresh.npy',fresh)
# component d6 reads (gross via event shuffle), vs tyler 16:51
def stdw(c):
    c=c.astype(float); lo,hi=np.percentile(c,[0.1,99.9]); c=np.clip(c,lo,hi); return (c-c.mean())/c.std()
comps={'gA5':('box1c_gA5comp_dm_d6.npy',.0375),'tb14':('box2_tb14max_d6.npy',.0175),'limp':('box1c_gA_i_limp_x_i_ctr_W_d6.npy',.01625),'anti10':('box1c_anti10_add_d6.npy',.01875),'cdm':('jules_cdm_meansim_d6.npy',-.0125)}
rng=np.random.default_rng(0); b0=auc(base,fresh)
for k,(f,g) in comps.items():
    c=stdw(np.load(D+f)); net=(auc(base+g*c,fresh)-b0)*1e6
    costs=[(auc(base+g*c.reshape(-1,10)[rng.permutation(n//10)].ravel(),fresh)-b0)*1e6 for _ in range(3)]
    print(f'  d6 {k:7s}: net {net:+6.1f} cost {np.mean(costs):+6.1f} gross {net-np.mean(costs):+6.1f}   (tyler d6 gross: gA5 -18, tb14 -2, limp +20, anti10 +15, cdm +34)')
L1=np.load(D+'box4_L1_d6.npy').astype(float); net=(auc(base+0.4*L1,fresh)-b0)*1e6; costs=[(auc(base+0.4*L1.reshape(-1,10)[rng.permutation(n//10)].ravel(),fresh)-b0)*1e6 for _ in range(3)]; print(f'  d6 L1 0.4: net {net:+6.1f} cost {np.mean(costs):+6.1f} gross {net-np.mean(costs):+6.1f} (tyler +62)')
J6=np.load(D+'box1_j6n16_d6.npy').astype(float); J6=(J6.reshape(-1,10)-J6.reshape(-1,10).mean(1,keepdims=True)).ravel(); J6/=J6.std(); net=(auc(base+0.025*J6,fresh)-b0)*1e6; print(f'  d6 J6 .025: net {net:+6.1f} (tyler gross +95)')
