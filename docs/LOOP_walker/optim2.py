import numpy as np, sys
from scipy.optimize import minimize
Sf=np.load(sys.argv[1]); names=list(Sf["names"]); grad=Sf["grad"]*1e6; H=Sf["H"]*1e6; R=Sf["boot"]*1e6; K=len(names); wray=Sf["wray"]
P9=list(range(7)); ix={n:i for i,n in enumerate(names)}; iD6,iD10,iJ6,iSW=ix["D6"],ix["D10"],ix["J6"],ix["SWAP"]; scale=[ix[k] for k in ("f24x","w6bx","r102x","r95x")]
one9=np.zeros(K); one9[P9]=1; c9_pub=(37+15.6)/0.24; a9_pub=c9_pub-39; a9=grad[P9]; rho0=a9_pub/a9.sum()
a6_pub=-16+0.5*H[iD6,iD6]; a10_pub=-48+0.5*H[iD10,iD10]
def apub(rp,rsw,rj,a10=a10_pub):
    a=np.zeros(K); a[P9]=rp*a9; a[iD6]=a6_pub; a[iD10]=a10; a[iJ6]=rj*grad[iJ6]; a[iSW]=rsw*grad[iSW]; a[scale]=grad[scale]; return a
fpub=lambda w,a: a@w-0.5*w@H@w
aE=apub(np.full(7,rho0),rho0,0.0)
def opt(a,lo,hi,fixed):
    b=[(lo[k],hi[k]) for k in range(K)]
    for k,v in fixed.items(): b[k]=(v,v)
    x0=np.clip(wray,[q[0] for q in b],[q[1] for q in b])
    return minimize(lambda w:-fpub(w,a),x0,jac=lambda w:-(a-H@w),bounds=b,method="L-BFGS-B").x
lo=np.zeros(K); hi=np.ones(K); hi[ix["R9"]]=0.4
fixS={k:0.0 for k in scale}; 
C={}
C["RAY (reference)"]=wray.copy()
C["A: P9 reweight + SWAP .5 (same-sign only)"]=opt(aE,lo,hi,{**fixS,iJ6:0,iD10:0})
lo2=lo.copy(); lo2[iD10]=-1.0; lo2[iD6]=-0.5
C["B: A + D10 flipped (public-anchor chase)"]=opt(aE,lo2,hi,{**fixS,iJ6:0})
w=wray.copy(); w[iSW]=1.0; C["C: RAY + full jb015 swap (lottery)"]=w
w=C["A: P9 reweight + SWAP .5 (same-sign only)"].copy(); w[iSW]=1.0; w[ix["cdm"]]=1.0; w[ix["L1"]]=1.0; C["D: A pushed (SWAP 1, cdm 1, L1 1)"]=w
w=C["B: A + D10 flipped (public-anchor chase)"].copy(); w[iSW]=1.0; C["E: B with SWAP 1 (chase + lottery)"]=w
w=wray.copy(); w[iD10]=-1.0; C["F: RAY - D10 only"]=w
rng=np.random.default_rng(0); M=20000; tau=0.5
Pm=np.eye(7)-np.outer(a9,a9)/(a9@a9); L=np.linalg.cholesky(tau**2*Pm+1e-12*np.eye(7))
sd_fresh=R[:,K+1:].std(0)/0.5*np.sqrt(0.7); sd_fresh[[iD6,iD10]]=0   # anchored: public linear term known on this split
print("rho_bundle %.3f ; a_pub: P9 pieces x%.2f, D6 %.1f, D10 %.1f ; prior per-direction rho ~ N(%.2f, %.2f)"%(rho0,rho0,a6_pub,a10_pub,rho0,tau))
print("\n%-44s %7s %6s %6s %7s %8s %8s | weights"%("candidate (weights on top of P5, RAY = .4 x P9)","E[pub]","sd","P>0","P>=+50","P>=+100","E[priv]"))
for nm,w in C.items():
    dw=w-wray
    rp=rho0+(L@rng.standard_normal((7,M))).T+rng.normal(0,10,(M,1))/a9.sum(); rsw=rng.normal(rho0,tau,M); rj=np.zeros(M)
    d=np.array([fpub(w,apub(rp[m],rsw[m],rj[m]))-fpub(wray,apub(rp[m],rsw[m],rj[m])) for m in range(M)])
    dwp=dw.copy(); dwp[P9]=dw[P9]-dw[P9].mean()
    noise=rng.standard_normal((M,K))*(sd_fresh*np.abs(dwp)); noise[:,P9]*=0.6
    curv=0.1*(0.5*dw@H@dw+wray@H@dw)*rng.standard_normal(M); d=d+noise.sum(1)+curv
    # private: info only. D10's private linear term = posterior rho10 (prior N(.34,.5) x public obs -0.98 +- 0.4) ~ -0.46 -> a_priv10 = -0.46*35; pieces/SWAP at prior-mean rho (no selection yet); public-split noise of the anchors does not transfer.
    rho10_post=(rho0/tau**2+(-0.98)/0.4**2)/(1/tau**2+1/0.4**2); apriv=apub(np.full(7,rho0),rho0,0.0,a10=rho10_post*grad[iD10]); apriv[iD6]=rho0*grad[iD6]
    priv=fpub(w,apriv)-fpub(wray,apriv)
    wz=", ".join("%s %.2f"%(names[k],w[k]) for k in range(K) if abs(w[k])>1e-3)
    print("%-44s %7.1f %6.1f %6.2f %7.3f %8.3f %8.1f | %s"%(nm,d.mean(),d.std(),(d>0).mean(),(d>=50).mean(),(d>=100).mean(),priv,wz))
print("\nSWAP alone on RAY: gain(s)=rho*107.8*s - 35.4*s^2 ; +100 needs rho >= %.2f at s=1, >= %.2f at s=1.5; P(rho_SW>=1.26 | prior)=%.3f"%((100+35.4)/107.8,(100+35.4*2.25)/(107.8*1.5),1-__import__('scipy.stats').stats.norm.cdf((1.26-rho0)/tau)))
print("Lineage check (rho ~ 1 for P5's own offsets): r102 2u public +43 -> a_pub %.0f vs a_val(from 14a) %.0f ; r95 2u +83 -> %.0f vs %.0f ; w6b 2u +36 -> %.0f vs %.0f"%((43+4*H[ix['r102x'],ix['r102x']]/2)/2,2*H[ix['r102x'],ix['r102x']],(83+4*H[ix['r95x'],ix['r95x']]/2)/2,2*H[ix['r95x'],ix['r95x']],(36+4*H[ix['w6bx'],ix['w6bx']]/2)/2,2*H[ix['w6bx'],ix['w6bx']]))
