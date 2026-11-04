"""Walker lane 2: per anchored direction, structure (event-mean vs within) on val and eval, val linear terms per part, public transfer ratio."""
import numpy as np, sys, pandas as pd
from scipy.stats import norm, rankdata
D=sys.argv[1]; D2=sys.argv[2]
Z=np.load(f"{D}/p5in_adx__pool_rg__pool_r6_rg.npz"); y=Z["y_va"].astype(np.int8); N=len(y); pos=y==1; n1=pos.sum(); n0=N-n1
ld=lambda p: np.load(p).astype(np.float64).ravel()
pr=lambda x: norm.ppf((rankdata(x)-0.5)/len(x))
em=lambda v: np.repeat(v.reshape(-1,10).mean(1),10); wi=lambda v: v-em(v)
def auc(s):
    o=np.argsort(s,kind="stable"); r=np.empty(N); r[o]=np.arange(1,N+1); return (r[pos].sum()-n1*(n1+1)/2)/(n1*n0)
z5=pr(ld(f"{D}/box2_PROBE_P5_va.npy")); A0=auc(z5)
csv=lambda n: pd.read_csv(f"{D2}/box2_PROBE_{n}.csv")["predicted_probability"].values.astype(np.float64)
c5=pr(csv("P5")); c6=pr(csv("P6")); c9=pr(csv("P9")); c10=pr(csv("P10")); print("eval rows",len(c5))
# directions: (name, va array, ev array, public delta e-6 at the given unit, base note)
f24v=ld(f"{D}/fm_f24_va.npy"); f24e=ld(f"{D2}/fm_f24_ev.npy")
dirs=[
 ("R102 (P2: +.02 user has-click)", 0.02*ld(f"{D}/box3_r102_va.npy"), 0.02*ld(f"{D2}/box3_r102_ev.npy"), 43, "user-level offset"),
 ("r95 split (P4)", ld(f"{D}/p5in_probe_p4__r95off_va.npy"), ld(f"{D2}/p5in_probe_p4__r95off_ev.npy"), 83, "user-level clogit, .147 m + .059 (z-m)"),
 ("W6b (P5: +.034 twin MNL)", 0.034*ld(f"{D}/wolf_w6b_va.npy"), 0.034*ld(f"{D2}/wolf_w6b_ev.npy"), 36, "member-like"),
 ("s2pt (P6: +.024 pop x taste within)", 0.024*ld(f"{D}/box4_s2pt_va.npy"), 0.024*ld(f"{D2}/box4_s2pt_ev.npy"), -16, "within-slate taste"),
 ("P6-P5 (CSV/va probit)", pr(ld(f"{D}/box2_PROBE_P6_va.npy"))-z5, c6-c5, -16, ""),
 ("P9-P5 (CSV/va probit)", pr(ld(f"{D}/box2_PROBE_P9_va.npy"))-z5, c9-c5, -39, "6 taste pieces"),
 ("  gA5 (.0375 std)", ld(f"{D}/box1c_gA5comp_dm_va.npy"), ld(f"{D2}/box1c_gA5comp_dm_ev.npy"), np.nan, "P9 piece"),
 ("  tb14max (.0175)", 0.0175*ld(f"{D}/rayin_gA__box2_gE_tb14max_va.npy"), 0.0175*ld(f"{D2}/rayin_gA__box2_gE_tb14max_ev.npy"), np.nan, "P9 piece, event-level"),
 ("  limp x ctr (.01625)", 0.01625*ld(f"{D}/box1c_gA_i_limp_x_i_ctr_W_va.npy"), 0.01625*ld(f"{D2}/box1c_gA_i_limp_x_i_ctr_W_ev.npy"), np.nan, "P9 piece"),
 ("  anti10 (.01875)", 0.01875*ld(f"{D}/box1c_anti10_add_va.npy"), 0.01875*ld(f"{D2}/box1c_anti10_add_ev.npy"), np.nan, "P9 piece"),
 ("  cdm (-.0125)", -0.0125*ld(f"{D}/jules_cdm_va.npy"), -0.0125*ld(f"{D2}/jules_cdm_ev.npy"), np.nan, "P9 piece"),
 ("  L1 (.4)", 0.4*ld(f"{D}/box4_L1_va.npy"), 0.4*ld(f"{D2}/box4_L1_ev.npy"), np.nan, "P9 piece"),
 ("J6-n16 (P10: +.025)", 0.025*ld(f"{D}/box1_j6n16_va.npy"), 0.025*ld(f"{D2}/box1_j6n16_ev.npy"), -48, "posterior over slate obs"),
 ("P10-P5 (CSV/va probit)", pr(ld(f"{D}/box2_PROBE_P10_va.npy"))-z5, c10-c5, -48, ""),
 ("f24 x.07 (in P5)", 0.07*f24v, 0.07*f24e, np.nan, "posterior swap member"),
 ("jb015-f24 swap (.07)", 0.07*(ld(f"{D}/magpie_f24jb015bu03_va.npy")-f24v), 0.07*(ld(f"{D2}/magpie_f24jb015bu03_ev.npy")-f24e), np.nan, "unanchored"),
]
print("%-38s | %7s %7s %5s | %7s %7s %5s | %6s %6s %6s %6s | %6s %6s | %5s %5s"%("direction","va sd","va em","wi%","ev sd","ev em","wi%","a_em","a_wi","a_tot","c_tot","f(1)","pub","rho","rho_em-only"))
rows=[]
for nm,va,ev,pub,note in dirs:
    va=va-va.mean(); ev=ev-ev.mean()
    e_v,w_v=em(va),wi(va); e_e,w_e=em(ev),wi(ev)
    wiv=w_v.var()/va.var(); wie=w_e.var()/ev.var()
    # linear terms per part via symmetric small steps (h=0.25 unit) + full quadratic via s=.5,1
    def lin(d):
        h=0.25; return (auc(z5+h*d)-auc(z5-h*d))/(2*h)*1e6
    a_em,a_wi=lin(e_v),lin(w_v); f1=(auc(z5+va)-A0)*1e6; f5=(auc(z5+0.5*va)-A0)*1e6
    c=(2*f5-f1)/(-0.5)  # f(s)=a s - c s^2: f(.5)=.5a-.25c, f(1)=a-c -> 2f(.5)-f(1)=-.25c*2+c... solve: a=4f(.5)-f(1)... 
    a=4*f5-f1; c=a-f1
    rho=(pub+c)/a if np.isfinite(pub) else np.nan
    print("%-38s | %7.4f %7.4f %5.0f | %7.4f %7.4f %5.0f | %6.0f %6.0f %6.0f %6.0f | %6.0f %6s | %5.2f"%(nm,va.std(),e_v.std(),100*wiv,ev.std(),e_e.std(),100*wie,a_em,a_wi,a,c,f1,("%+d"%pub if np.isfinite(pub) else "-"),rho))
