import numpy as np
f = np.load("fe2/r2_feats.npz")
ks = ["gap","hour","dow","nprior","nhist","d_last_ev","d_last_clk","tenure","newuser","pop_mean","pop_r_mean","ctr_mean","newitem_frac","age_mean","pop_sd"]
for k in ks:
    s = []
    for n in ("va","d6","ev"):
        x = f[f"{n}_{k}"].astype(float); nn = np.isnan(x).mean(); x = x[~np.isnan(x)]
        q = np.percentile(x, [10,50,90])
        s.append(f"{n}: mean {x.mean():.3g} p10/50/90 {q[0]:.3g}/{q[1]:.3g}/{q[2]:.3g} nan {nn:.2f}")
    print(k.ljust(12), " | ".join(s))
for n in ("va","d6","ev"):
    np_ = f[f"{n}_nprior"]; print(n, "nprior bins 0/1-5/6-20/21+:", [round(float(m),3) for m in ((np_==0).mean(), ((np_>=1)&(np_<=5)).mean(), ((np_>=6)&(np_<=20)).mean(), (np_>=21).mean())],
      "nhist0", round(float((f[f'{n}_nhist']==0).mean()),3), "dow", np.round(np.bincount(f[f'{n}_dow'].astype(int),minlength=7)/len(np_),3))
