"""Walker lane 2b: val vs eval population (history depth, delay, user activity, cold users) and stratified val gains per direction."""
import numpy as np, sys, pandas as pd
from scipy.stats import norm, rankdata
D,D2,D3=sys.argv[1:4]
Z=np.load(f"{D}/p5in_adx__pool_rg__pool_r6_rg.npz"); y=Z["y_va"].astype(np.int8); N=len(y); vri=Z["va_rowidx"]; erid=Z["ev_rowid"]
T=np.load(f"{D3}/data/train.npz"); EV=np.load(f"{D3}/data/eval.npz")
ld=lambda p: np.load(p).astype(np.float64).ravel(); pr=lambda x: norm.ppf((rankdata(x)-0.5)/len(x))
# val event attributes
ev_va=T["r_ev"][vri].reshape(-1,10)[:,0]; assert (T["r_ev"][vri].reshape(-1,10)==ev_va[:,None]).all()
dep_va=np.diff(T["h_off"])[ev_va]; dt_va=T["e_dt"][ev_va]; tb_va=T["e_tb"][ev_va]; ts_va=T["e_ts"][ev_va]; u_va=T["e_user"][ev_va]
# user activity: number of train events of the user with ts < this event's ts
order=np.lexsort((T["e_ts"],T["e_user"])); eu=T["e_user"][order]; ets=T["e_ts"][order]
def prior_count(users,tss):
    # count train events with same user and ts < tss
    key_lo=np.searchsorted(eu,users,side="left")
    # within the user's block, count ts < tss
    out=np.empty(len(users),dtype=np.int64)
    for i,(u,t,lo) in enumerate(zip(users,tss,key_lo)):
        hi=np.searchsorted(eu,u,side="right"); out[i]=np.searchsorted(ets[lo:hi],t,side="left")
    return out
act_va=prior_count(u_va,ts_va)
# eval events
ev_ev=np.arange(len(EV["e_user"])); dep_ev=np.diff(EV["h_off"]); dt_ev=EV["e_dt"]; tb_ev=EV["e_tb"]; u_ev=EV["e_user"]; ts_ev=EV["e_ts"]
tr_cnt=np.bincount(T["e_user"],minlength=max(T["e_user"].max(),u_ev.max())+1)
act_ev=tr_cnt[u_ev]  # all train events (train precedes eval); add eval events before within the eval period
o2=np.lexsort((ts_ev,u_ev)); rank_in_user=np.empty(len(u_ev),dtype=np.int64); 
_,first=np.unique(u_ev[o2],return_index=True); pos=np.arange(len(u_ev)); grp_start=np.repeat(first,np.diff(np.r_[first,len(u_ev)])); rank_in_user[o2]=pos-grp_start
act_ev=act_ev+rank_in_user
cold_va=(act_va==0); cold_ev=(tr_cnt[u_ev]==0)
print("period: train ts %d..%d  val ts %d..%d  eval ts %d..%d (days %.1f / %.1f / %.1f)"%(T["e_ts"].min(),T["e_ts"].max(),ts_va.min(),ts_va.max(),ts_ev.min(),ts_ev.max(),(T["e_ts"].max()-T["e_ts"].min())/86400,(ts_va.max()-ts_va.min())/86400,(ts_ev.max()-ts_ev.min())/86400))
def desc(nm,a,b):
    qs=[10,25,50,75,90]; print("%-22s val mean %7.2f pct %s | eval mean %7.2f pct %s"%(nm,a.mean(),np.percentile(a,qs).astype(int),b.mean(),np.percentile(b,qs).astype(int)))
desc("history depth",dep_va,dep_ev); desc("delay e_dt",dt_va,dt_ev); desc("time bucket e_tb",tb_va,tb_ev); desc("user prior events",act_va,act_ev)
print("cold users (no earlier event): val %.3f eval %.3f ; users seen in train: eval %.3f"%(cold_va.mean(),(act_va==0).mean(),(tr_cnt[u_ev]>0).mean()))
print("eval users' train events (all): mean %.1f median %d ; val users' prior events mean %.1f median %d"%(tr_cnt[u_ev].mean(),np.median(tr_cnt[u_ev]),act_va.mean(),np.median(act_va)))
# val click rate by strata, for reference
yev=y.reshape(-1,10).max(1)
# directions on val (probit units on top of z5)
z5=pr(ld(f"{D}/box2_PROBE_P5_va.npy"))
f24v=ld(f"{D}/fm_f24_va.npy")
dirs={"R102 (+.02 from P5)":0.02*ld(f"{D}/box3_r102_va.npy"),"r95 split (+1 from P5)":ld(f"{D}/p5in_probe_p4__r95off_va.npy"),"W6b (+.034 from P5)":0.034*ld(f"{D}/wolf_w6b_va.npy"),
 "s2pt (P6)":pr(ld(f"{D}/box2_PROBE_P6_va.npy"))-z5,"P9-P5":pr(ld(f"{D}/box2_PROBE_P9_va.npy"))-z5,"gA5 piece":ld(f"{D}/box1c_gA5comp_dm_va.npy"),"tb14max piece":0.0175*ld(f"{D}/rayin_gA__box2_gE_tb14max_va.npy"),
 "cdm piece":-0.0125*ld(f"{D}/jules_cdm_va.npy"),"L1 piece":0.4*ld(f"{D}/box4_L1_va.npy"),"J6 (P10)":pr(ld(f"{D}/box2_PROBE_P10_va.npy"))-z5,"jb015 swap":0.07*(ld(f"{D}/magpie_f24jb015bu03_va.npy")-f24v),"f24 +.07":0.07*f24v}
def auc_rows(s,m):
    yy=y[m]; p=yy==1; n1=p.sum(); n0=len(yy)-n1; o=np.argsort(s[m],kind="stable"); r=np.empty(len(yy)); r[o]=np.arange(1,len(yy)+1); return (r[p].sum()-n1*(n1+1)/2)/(n1*n0)
def strata(v_va,v_ev,edges,label):
    b_va=np.digitize(v_va,edges); b_ev=np.digitize(v_ev,edges); nb=len(edges)+1
    share_va=np.bincount(b_va,minlength=nb)/len(b_va); share_ev=np.bincount(b_ev,minlength=nb)/len(b_ev)
    print("\n== strata by %s, edges %s: val share %s | eval share %s | val event click rate %s"%(label,edges,np.round(share_va,3),np.round(share_ev,3),np.round([yev[b_va==k].mean() for k in range(nb)],3)))
    print("%-24s "%"direction"+" ".join("%8s"%("f(1) s%d"%k) for k in range(nb))+"   val-all  eval-mix(val-strata reweighted)  ratio")
    for nm,d in dirs.items():
        rowm=np.repeat(b_va,10); fs=[]
        for k in range(nb):
            m=rowm==k; fs.append((auc_rows(z5+d,m)-auc_rows(z5,m))*1e6)
        fs=np.array(fs); fall=(auc_rows(z5+d,np.ones(N,bool))-auc_rows(z5,np.ones(N,bool)))*1e6
        mix_va=(fs*share_va).sum(); mix_ev=(fs*share_ev).sum()
        print("%-24s "%nm+" ".join("%8.0f"%f for f in fs)+"   %7.0f  %7.0f (strata-sum val %.0f)  %5.2f"%(fall,mix_ev,mix_va,mix_ev/mix_va if abs(mix_va)>1 else np.nan))
strata(dep_va,dep_ev,[1,5,20],"history depth (0 / 1-4 / 5-19 / 20+)")
strata(act_va,act_ev,[1,3,10],"user prior events (0 / 1-2 / 3-9 / 10+)")
strata(dt_va,dt_ev,list(np.unique(np.percentile(dt_ev,[33,66])).astype(int)),"delay e_dt terciles (eval)")
