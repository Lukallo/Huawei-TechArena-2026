"""ChatGPT R2: small residual head trained with CROSS-EVENT pairwise AUC loss vs BCE, on the eval-like split.
Leak-safe: 2-fold on validation events (residual never sees its own fold's labels). Compares base score,
BCE-residual, and pairwise-residual. Primary metric global AUC, paired event bootstrap."""
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
torch.set_num_threads(12); torch.manual_seed(0)
cols=open("data/v4ucu_cols.txt").read().split("\n")
X=np.load("data/v4ucu_Xva.npy"); y=np.load("data/v4ucu_yva.npy")
j=cols.index("postU_pclick"); lgt=lambda p:np.log(np.clip(p,1e-7,1-1e-7)/(1-np.clip(p,1e-7,1-1e-7)))
s0=lgt(np.load("data/v4ucu_bb_va.npy"))               # current backbone logit = base score
# compact leak-safe feature set for the residual (standardized)
keep=[c for c in ["postU_pclick","postU_pany","ft_roc","svd_full_cos","u_ctr2","u_noclick_util","in_hist_cnt",
      "ui_lc","i_lc_all","h_len","hrs_since_cut","sph_roc","mf_score","postF_pany"] if c in cols]
F=X[:,[cols.index(c) for c in keep]].astype(np.float32); F=np.sign(F)*np.log1p(np.abs(F))
F=(F-F.mean(0))/(F.std(0)+1e-6); F=np.clip(F,-5,5)
ne=len(y)//10; fold=np.repeat(np.random.default_rng(0).integers(0,2,ne),10)
pos_all=np.where(y==1)[0]
def train_resid(mask_tr, pairwise):
    Ft=torch.from_numpy(F[mask_tr]); s0t=torch.from_numpy(s0[mask_tr].astype(np.float32)); yt=torch.from_numpy(y[mask_tr].astype(np.float32))
    pos=np.where(y[mask_tr]==1)[0]; neg=np.where(y[mask_tr]==0)[0]
    net=nn.Sequential(nn.Linear(F.shape[1],32),nn.GELU(),nn.Linear(32,1))
    opt=torch.optim.AdamW(net.parameters(),lr=3e-3,weight_decay=1e-3); rng=np.random.default_rng(1)
    for it in range(1500):
        if pairwise:
            pi=rng.choice(pos,4096); nj=rng.choice(neg,4096)             # cross-event (same-event negligible)
            gi=net(Ft[pi]).squeeze(1); gj=net(Ft[nj]).squeeze(1)
            diff=(s0t[pi]+gi)-(s0t[nj]+gj); loss=torch.log1p(torch.exp(-diff)).mean()
        else:
            bi=rng.choice(len(pos)+len(neg),8192); bi=np.r_[pos,neg][bi]
            g=net(Ft[bi]).squeeze(1); loss=nn.functional.binary_cross_entropy_with_logits(s0t[bi]+g,yt[bi])
        loss=loss+1e-3*sum((p**2).mean() for p in net.parameters())
        opt.zero_grad(); loss.backward(); opt.step()
    return net
out_bce=s0.copy(); out_pw=s0.copy()
for k in (0,1):
    tr=fold!=k; te=fold==k
    net_b=train_resid(tr,False); net_p=train_resid(tr,True)
    with torch.no_grad():
        out_bce[te]=s0[te]+net_b(torch.from_numpy(F[te])).squeeze(1).numpy()
        out_pw[te]=s0[te]+net_p(torch.from_numpy(F[te])).squeeze(1).numpy()
Y=y.reshape(ne,10);rng=np.random.default_rng(2)
def paired(a,b):
    d=[roc_auc_score(Y[i].ravel(),b.reshape(ne,10)[i].ravel())-roc_auc_score(Y[i].ravel(),a.reshape(ne,10)[i].ravel()) for i in (rng.integers(0,ne,ne) for _ in range(300))]
    return f"{np.mean(d):+.5f} ({np.percentile(d,2.5):+.5f}..{np.percentile(d,97.5):+.5f})"
print(f"base score            {roc_auc_score(y,s0):.5f}")
print(f"+ BCE residual        {roc_auc_score(y,out_bce):.5f}   vs base {paired(s0,out_bce)}")
print(f"+ pairwise-AUC residual {roc_auc_score(y,out_pw):.5f}   vs base {paired(s0,out_pw)}")
