"""Walker: public-anchored joint optimum on top of RAY + Monte Carlo over per-direction transfer ratios."""
import numpy as np, sys
from scipy.optimize import minimize
Sf=np.load(sys.argv[1]); names=list(Sf["names"]); grad=Sf["grad"]*1e6; H=Sf["H"]*1e6; R=Sf["boot"]*1e6; K=len(names); wray=Sf["wray"]
P9=list(range(7)); iD6=names.index("D6"); iD10=names.index("D10"); iJ6=names.index("J6"); iSW=names.index("SWAP"); scale=[names.index(k) for k in ("f24x","w6bx","r102x","r95x")]
one9=np.zeros(K); one9[P9]=1
c9_val=0.5*one9@H@one9; a9_val=grad@one9
# public anchors on the P9 line: f(1)=-39, f(0.4)=+37 -> a - c = -39, .4a - .16c = 37
c9_pub=(37+15.6)/0.24; a9_pub=c9_pub-39
print("P9 line: val a %.1f c %.1f | public a %.1f c %.1f  -> rho_bundle %.3f, curvature ratio %.3f"%(a9_val,c9_val,a9_pub,c9_pub,a9_pub/a9_val,c9_pub/c9_val))
a6_pub=-16+0.5*H[iD6,iD6]; a10_pub=-48+0.5*H[iD10,iD10]
print("D6: val a %.1f -> pub a %.1f rho %.2f | D10: val a %.1f -> pub a %.1f rho %.2f"%(grad[iD6],a6_pub,a6_pub/grad[iD6],grad[iD10],a10_pub,a10_pub/grad[iD10]))
rho0=a9_pub/a9_val
def apub(rho_pieces, rho_sw, rho_j6):
    a=np.zeros(K); a[P9]=rho_pieces*grad[P9]; a[iD6]=a6_pub; a[iD10]=a10_pub; a[iJ6]=rho_j6*grad[iJ6]; a[iSW]=rho_sw*grad[iSW]; a[scale]=grad[scale]  # lineage: rho~1
    return a
fpub=lambda w,a: a@w-0.5*w@H@w
aE=apub(np.full(7,rho0),rho0,0.0)
print("check: RAY expected public vs P5 = %.1f (obs +37)"%fpub(wray,aE))
def opt(a, lo, hi, fixed={}):
    bounds=[(lo[k],hi[k]) for k in range(K)]
    for k,v in fixed.items(): bounds[k]=(v,v)
    x0=np.clip(wray,[b[0] for b in bounds],[b[1] for b in bounds])
    r=minimize(lambda w:-fpub(w,a),x0,jac=lambda w:-(a-H@w),bounds=bounds,method="L-BFGS-B")
    return r.x
lo=np.zeros(K); hi=np.ones(K)*1.0; hi[names.index("R9")]=0.4   # no sign flips (mia), stay inside the fitted box, R9 capped at RAY's level
fixJ6={iJ6:0.0}; fixscale={k:0.0 for k in scale}
cands={}
cands["RAY"]=wray.copy()
w=wray.copy(); w[iSW]=a_sw=max(0,(aE[iSW]-H[iSW]@wray)/H[iSW,iSW]); cands["RAY+SWAP(s*)"]=w
cands["P9-block reweight"]=opt(aE,lo,hi,{**fixJ6,**fixscale,iSW:0.0,iD6:0.0,iD10:0.0})
cands["joint (P9 block + SWAP + D6)"]=opt(aE,lo,hi,{**fixJ6,**fixscale,iD10:0.0})
cands["joint unconstrained-sign (all 15)"]=opt(aE,-np.ones(K)*1.0,hi,{})
w=wray.copy(); w[names.index("cdm")]=0.8; w[names.index("L1")]=0.7; cands["RAY, cdm 0.8 L1 0.7"]=w
w=wray.copy(); w[iSW]=0.5; w[names.index("cdm")]=0.8; w[names.index("L1")]=0.7; cands["RAY, cdm .8 L1 .7, SWAP .5"]=w
w=wray.copy(); w[P9]=0.5; cands["walk 0.5"]=w
# MC: rho_pieces ~ N(rho0, tau^2) conditioned on sum a_k rho_k = a9_pub (+ anchor noise sd 10); rho_sw ~ N(rho0, tau^2); fresh public noise per direction; curvature transfer +-10%
rng=np.random.default_rng(0); M=20000; tau=float(sys.argv[2]) if len(sys.argv)>2 else 0.5
a9=grad[P9]; Pm=np.eye(7)-np.outer(a9,a9)/(a9@a9); L=np.linalg.cholesky(tau**2*Pm+1e-12*np.eye(7))
sd_fresh=R[:,K+1:].std(0)/0.5*np.sqrt(0.7)   # sd per unit weight of a NEW direction's public realisation (bootstrap of f(+.5) on RAY, scaled)
sd_fresh[P9]=sd_fresh[P9]  # pieces are NOT new: their split noise is tied to the P9 anchor; handled below via the sum constraint -> only the orthogonal part is fresh
print("fresh public sd per unit weight (e-6):",dict(zip(names,np.round(sd_fresh,1))))
print("\n%-34s %8s %8s %8s %8s %8s | weights (nonzero)"%("candidate","E[dpub]","sd","P>0","P>=+50","P>=+100"))
rows=[]
for nm,w in cands.items():
    dw=w-wray
    rp=rho0+(L@rng.standard_normal((7,M))).T + rng.normal(0,10,(M,1))/a9.sum()   # anchor noise on a9_pub ~ +-10
    rsw=rng.normal(rho0,tau,M); rj=np.minimum(rng.normal(rho0,tau,M),0.0) if dw[iJ6]!=0 else np.zeros(M)
    d=np.empty(M)
    for m in range(M):
        a=apub(rp[m],rsw[m],rj[m]); d[m]=fpub(w,a)-fpub(wray,a)
    # fresh public-split noise: for pieces only the part orthogonal to the bundle (their own split noise minus the shared component); approximate: pieces' fresh sd * |dw| but remove the projection on the bundle direction
    dwp=dw.copy(); proj=(dw[P9]@np.ones(7))/7; dwp[P9]=dw[P9]-proj   # the uniform-shrink part of the move along the bundle is anchored
    noise=rng.standard_normal((M,K))*(sd_fresh*np.abs(dwp)); noise[:,P9]*=0.6  # pieces: 60% of their split noise is unshared with the bundle (corr of pieces' subset f(1) with the bundle's, see boot)
    curv=0.1*(0.5*dw@H@dw+wray@H@dw)*rng.standard_normal(M)
    d=d+noise.sum(1)+curv
    wz={names[k]:round(float(w[k]),2) for k in range(K) if abs(w[k])>1e-3}
    print("%-34s %8.1f %8.1f %8.2f %8.3f %8.4f | %s"%(nm,d.mean(),d.std(),(d>0).mean(),(d>=50).mean(),(d>=100).mean(),wz))
    rows.append((nm,d.mean(),d.std(),(d>=100).mean(),wz))
# what would it take: rho needed on the P9 pieces (uniform) for the optimum to reach +100 over RAY
print("\nrequired: uniform rho on all pieces + SWAP such that the constrained optimum gains +100 over RAY:")
for rho in (0.34,0.5,0.6,0.8,1.0):
    a=apub(np.full(7,rho),rho,0.0); w=opt(a,lo,np.ones(K)*1.5,{**fixJ6,**fixscale,iD10:0.0}); print("rho %.2f: opt gain over RAY %.1f (vs P5 %.1f) at %s"%(rho,fpub(w,a)-fpub(wray,a),fpub(w,a),{names[k]:round(float(w[k]),2) for k in range(K) if abs(w[k])>1e-3}))
# correlation of pieces' subset response with bundle's (justifies the 0.6)
Rb=R[:,:K]; print("\ncorr of public-size f(1) across subsets, piece vs P9 bundle (sum):", np.round([np.corrcoef(Rb[:,k],Rb[:,P9].sum(1))[0,1] for k in P9],2))
