"""fm-bomb-5: residual mining of P5 by label-free slate composition. Event descriptors (P5 shape inside the slate,
exposure / novelty / repeat mix of the slate) used as (i) event-level offsets, (ii) within-slate temperature
(cen(P5) x descriptor), (iii) rank-in-slate shape terms. Gate.one over P5, user folds, halves early<12h / late.
Leak-free: features from data/fm_b4_feat_va.npz (train events < C4, own slate, own history h_ts < event) + P5 itself."""
import sys, numpy as np
sys.path.insert(0,'docs/LOOP_feinmaster/diag')
from fm_d3_common import Gate, cen
from sklearn.metrics import roc_auc_score as AUC
z=np.load('/home/reddy/fm_pool/pool_r6_rg.npz'); y=z['y_va'].astype(int)
s0=np.load('/home/reddy/fm_p5/box2_PROBE_P5_va.npy').astype(float); N=len(y); E=N//10
F={k:v.astype(float) for k,v in np.load('data/fm_b4_feat_va.npz').items()}
early=F['dh']<12
std=lambda a:(a-a.mean())/(a.std()+1e-12)
ev=lambda a: a.reshape(E,10)
rep=lambda a: np.repeat(a,10)
G=Gate(y,s0,E)
S=ev(s0); Sd=S-S.mean(1,keepdims=True)
srt=np.sort(S,1)[:,::-1]
p=np.exp(S-S.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
D={}
D['ent']=-(p*np.log(p+1e-12)).sum(1)
D['gap12']=srt[:,0]-srt[:,1]
D['gap1m']=srt[:,0]-S.mean(1)
D['sd']=S.std(1)
D['nstrong']=(S>np.quantile(s0,0.9)).sum(1).astype(float)
li=ev(np.log1p(F['icnt'])); D['li_mean']=li.mean(1); D['li_sd']=li.std(1)
D['fr_new']=(ev(F['icnt'])<5).mean(1)
D['fr_rep']=(ev(F['nclk'])>0).mean(1)
ctr=ev((F['iclk']+1)/(F['icnt']+30)); D['ctr_sd']=np.log(ctr).std(1)
D['corr_s_li']=np.array([0.0]*E)
a=Sd; b=li-li.mean(1,keepdims=True); D['corr_s_li']=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1)+1e-12)
rk=np.argsort(np.argsort(-S,1),1).astype(float)   # 0 = top
R={'top1':(rk==0).astype(float),'top2':(rk<=1).astype(float),'rank':rk,'log_rank':np.log1p(rk)}
rng=np.random.default_rng(5)
def run(zc,tag):
    if not np.isfinite(zc).all() or zc.std()==0: return
    d,gs,oof=G.one(zc,tag)
    e=np.mean([AUC(y[(G.fold==f)&early],oof[(G.fold==f)&early])-AUC(y[(G.fold==f)&early],s0[(G.fold==f)&early]) for f in range(4)])
    l=np.mean([AUC(y[(G.fold==f)&~early],oof[(G.fold==f)&~early])-AUC(y[(G.fold==f)&~early],s0[(G.fold==f)&~early]) for f in range(4)])
    print(f'      early {e:+.6f} late {l:+.6f}',flush=True)
for i in range(2): run(cen(rng.standard_normal(N)),f'noise_cen{i}'); run(std(rep(rng.standard_normal(E))),f'noise_ev{i}')
run(cen(rng.standard_normal(N))*rep(std(D['sd'])),'noise_x')
print('descriptor corr with P5 event mean:',{k:round(float(np.corrcoef(v,S.mean(1))[0,1]),3) for k,v in D.items()})
for k,v in D.items():
    run(std(rep(v)),f'EV {k}')
    run(cen(s0*rep(std(v))),f'TEMP cen(P5)x{k}')
for k,v in R.items():
    run(cen(v.ravel()),f'RANK {k}')
    for kk in ('ent','gap12','nstrong','fr_rep'):
        run(cen(v.ravel()*rep(std(D[kk]))),f'RANK {k}x{kk}')
# item novelty inside slate x slate novelty mix
run(cen(np.log1p(F['icnt'])*rep(std(D['fr_new']))),'ROW logicnt x fr_new')
run(cen((F['nclk']>0)*rep(std(D['fr_rep']))),'ROW rep x fr_rep')
run(cen((F['nclk']>0)*rep(std(D['gap12']))),'ROW rep x gap12')
