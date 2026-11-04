import numpy as np, sys
from scipy.stats import norm, rankdata
D,D2,D3=sys.argv[1:4]
Z=np.load(f"{D}/p5in_adx__pool_rg__pool_r6_rg.npz"); y=Z["y_va"].astype(np.int8); N=len(y); vri=Z["va_rowidx"]
T=np.load(f"{D3}/data/train.npz"); EV=np.load(f"{D3}/data/eval.npz")
ld=lambda p: np.load(p).astype(np.float64).ravel(); pr=lambda x: norm.ppf((rankdata(x)-0.5)/len(x))
em=lambda v: np.repeat(v.reshape(-1,10).mean(1),10); wi=lambda v: v-em(v)
ev_va=T["r_ev"][vri].reshape(-1,10)[:,0]; u_va=T["e_user"][ev_va]; ts_va=T["e_ts"][ev_va]
order=np.lexsort((T["e_ts"],T["e_user"])); eu=T["e_user"][order]; ets=T["e_ts"][order]
act=np.empty(len(u_va),dtype=np.int64)
for i,(u,t) in enumerate(zip(u_va,ts_va)):
    lo=np.searchsorted(eu,u,"left"); hi=np.searchsorted(eu,u,"right"); act[i]=np.searchsorted(ets[lo:hi],t,"left")
u_ev=EV["e_user"]; tr_cnt=np.bincount(T["e_user"],minlength=max(T["e_user"].max(),u_ev.max())+1)
o2=np.lexsort((EV["e_ts"],u_ev)); _,first=np.unique(u_ev[o2],return_index=True); riu=np.empty(len(u_ev),dtype=np.int64); riu[o2]=np.arange(len(u_ev))-np.repeat(first,np.diff(np.r_[first,len(u_ev)]))
act_ev=tr_cnt[u_ev]+riu
edges=[1,3,10]; b=np.digitize(act,edges); be=np.digitize(act_ev,edges); nb=4; sh_va=np.bincount(b,minlength=nb)/len(b); sh_ev=np.bincount(be,minlength=nb)/len(be); rowm=np.repeat(b,10)
def auc_rows(s,m=None):
    if m is None: m=np.ones(N,bool)
    yy=y[m]; p=yy==1; n1=p.sum(); n0=len(yy)-n1; o=np.argsort(s[m],kind="stable"); r=np.empty(len(yy)); r[o]=np.arange(1,len(yy)+1); return (r[p].sum()-n1*(n1+1)/2)/(n1*n0)
z5=pr(ld(f"{D}/box2_PROBE_P5_va.npy"))
print("P5 val AUC %.5f ; event-mean part alone %.5f ; within part alone %.5f ; AUC of a within-only scorer with perfect event means? n/a"%(auc_rows(z5),auc_rows(em(z5)),auc_rows(wi(z5))))
print("P5 variance split: em %.2f within %.2f"%(em(z5).var()/z5.var(),wi(z5).var()/z5.var()))
f24v=ld(f"{D}/fm_f24_va.npy")
inP5={"R102 .02":0.02*ld(f"{D}/box3_r102_va.npy"),"r95 split":ld(f"{D}/p5in_probe_p4__r95off_va.npy"),"W6b .034":0.034*ld(f"{D}/wolf_w6b_va.npy"),"f24 .07":0.07*f24v}
adds={"s2pt (P6)":pr(ld(f"{D}/box2_PROBE_P6_va.npy"))-z5,"P9-P5":pr(ld(f"{D}/box2_PROBE_P9_va.npy"))-z5,"gA5":ld(f"{D}/box1c_gA5comp_dm_va.npy"),"tb14max":0.0175*ld(f"{D}/rayin_gA__box2_gE_tb14max_va.npy"),
 "limp x ctr":0.01625*ld(f"{D}/box1c_gA_i_limp_x_i_ctr_W_va.npy"),"anti10":0.01875*ld(f"{D}/box1c_anti10_add_va.npy"),"cdm":-0.0125*ld(f"{D}/jules_cdm_va.npy"),"L1":0.4*ld(f"{D}/box4_L1_va.npy"),
 "J6 (P10)":pr(ld(f"{D}/box2_PROBE_P10_va.npy"))-z5,"jb015 swap":0.07*(ld(f"{D}/magpie_f24jb015bu03_va.npy")-f24v)}
print("\nactivity strata (user prior events 0 / 1-2 / 3-9 / 10+): val share %s eval share %s"%(np.round(sh_va,3),np.round(sh_ev,3)))
print("%-12s %-6s | %6s %6s %6s %6s | %7s %7s %6s | em/wi split of total gain: %6s %6s | pub  rho"%("direction","kind","s0","s1","s2","s3","val","evalmix","ratio","a_em","a_wi"))
pub={"R102 .02":43,"r95 split":83,"W6b .034":36,"s2pt (P6)":-16,"P9-P5":-39,"J6 (P10)":-48}
for nm,d in list(inP5.items())+list(adds.items()):
    if nm in inP5: base=z5-d; kind="in-P5"
    else: base=z5; kind="add"
    fs=np.array([(auc_rows(base+d,rowm==k)-auc_rows(base,rowm==k))*1e6 for k in range(nb)]); fall=(auc_rows(base+d)-auc_rows(base))*1e6
    h=0.25; a_em=(auc_rows(base+h*em(d))-auc_rows(base-h*em(d)))/(2*h)*1e6; a_wi=(auc_rows(base+h*wi(d))-auc_rows(base-h*wi(d)))/(2*h)*1e6
    f5=(auc_rows(base+0.5*d)-auc_rows(base))*1e6; a=4*f5-fall; c=a-fall
    p=pub.get(nm,np.nan); rho=(p+c)/a if np.isfinite(p) else np.nan
    print("%-12s %-6s | %6.0f %6.0f %6.0f %6.0f | %7.0f %7.0f %6.2f | %6.0f %6.0f (a %4.0f c %4.0f) | %s %s"%(nm,kind,*fs,fall,(fs*sh_ev).sum()/(fs*sh_va).sum()*fall,(fs*sh_ev).sum()/(fs*sh_va).sum(),a_em,a_wi,a,c,("%+d"%p if np.isfinite(p) else "  -"),("%.2f"%rho if np.isfinite(rho) else "")))
