#!/usr/bin/env python3
"""box3 pre-test: short-timescale item state (hour-level 'trending'). Train rows only, no model.
(a) impression burst: item's impressions in the same clock-hour by OTHER events / its mean hourly impressions -> within-event AUC
(b) hourly CTR: item's clicks/impressions in the same hour from other events (shrunk to its week CTR) vs its week CTR (LOO),
    within-event AUC of each and of the difference; also +-3h windows. Diagnostic of time-varying item appeal."""
import numpy as np, pandas as pd
T=np.load("data/train.npz"); r_ev,r_item,y=T["r_ev"],T["r_item"].astype(np.int64),T["r_click"].astype(np.int64)
NI=50000; hr=((T["e_ts"][r_ev]-1737331200)//3600).astype(np.int64); NH=hr.max()+1
Y=y.reshape(-1,10); assert (np.diff(r_ev.reshape(-1,10),axis=1)==0).all()
has=Y.sum(1)==1
def wauc(s):
    S=s.reshape(-1,10)[has]; Yh=Y[has]; ps=(S*Yh).sum(1,keepdims=True)
    return float(((S<ps).sum(1)+0.5*((S==ps).sum(1)-1)).mean()/9)
imp_i=np.bincount(r_item,minlength=NI).astype(float); clk_i=np.bincount(r_item,weights=y,minlength=NI)
for W in (0,3,12):
    key=r_item*NH+hr
    ih=np.bincount(key,minlength=NI*NH).astype(float); ch=np.bincount(key,weights=y,minlength=NI*NH)
    if W:
        ih2=ih.reshape(NI,NH); ch2=ch.reshape(NI,NH)
        k=np.ones(2*W+1); ih=np.apply_along_axis(lambda v: np.convolve(v,k,'same'),1,ih2).ravel(); ch=np.apply_along_axis(lambda v: np.convolve(v,k,'same'),1,ch2).ravel()
    nh=ih[key]-1; chh=ch[key]-y            # leave own row out
    span=2*W+1
    burst=nh/(imp_i[r_item]/NH*span)
    wk_ctr=(clk_i[r_item]-y+0.0629*20)/(imp_i[r_item]-1+20)
    h_ctr=(chh+wk_ctr*20)/(nh+20)
    print(f"window +-{W}h: burst within {wauc(burst):.4f} | week CTR(LOO) {wauc(wk_ctr):.4f} | hour CTR {wauc(h_ctr):.4f} | hour-week diff {wauc(h_ctr-wk_ctr):.4f} | log ratio {wauc(np.log(h_ctr/wk_ctr)):.4f}",flush=True)
# shuffle null for hour CTR: permute hours within item
rng=np.random.default_rng(0); hp=hr.copy(); o=np.argsort(r_item,kind='stable'); 
for a,b in zip(*[np.r_[0,np.flatnonzero(np.diff(r_item[o]))+1],np.r_[np.flatnonzero(np.diff(r_item[o]))+1,len(o)]]): hp[o[a:b]]=rng.permutation(hr[o[a:b]])
key=r_item*NH+hp; ih=np.bincount(key,minlength=NI*NH).astype(float); ch=np.bincount(key,weights=y,minlength=NI*NH)
nh=ih[key]-1; chh=ch[key]-y; wk=(clk_i[r_item]-y+0.0629*20)/(imp_i[r_item]-1+20); h=(chh+wk*20)/(nh+20)
print(f"NULL (hours shuffled within item) +-0h: hour-week diff {wauc(h-wk):.4f} | burst {wauc(nh/(imp_i[r_item]/NH)):.4f}")
