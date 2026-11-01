# Discoverer round 7, lab step 2: candidate estimators on twin v3. One arm per invocation: ARM=<name>.
# Every sphere-fit arm starts from the production start vectors (ft warm 0.5, projected to the 8-sphere).
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import mem
while mem()[0] < 4.0:      # coordinator rule: launch an arm only with >= 4 GB free
    print(f'waiting for 4 GB free (now {mem()[0]:.2f})', flush=True); time.sleep(120)
from r7_fit import *

ARM = os.environ['ARM']; ram(f'start {ARM}')
V8 = project8(run_ft(warm_w=0.5))
base_p = f'{TW_DIR}/r7_V_base.npy'


def sph(name, V0=V8, **o):
    sf = SphFit(V0, **o); V = sf.fit(); np.save(f'{TW_DIR}/r7_V_{ARM}.npy', V)
    return evaluate(V, name, extra=dict(dev=sf.best_dev, opts={k: v for k, v in o.items() if k != 'ufix'},
                                       ab=sf.ab.detach().numpy().tolist(), beta=float(sf.beta)))


def avg_aligned(Vs, w):
    ref = Vs[0]; acc = np.zeros_like(ref, dtype=np.float64)
    for V in Vs:
        acc += align(V.astype(np.float64), ref.astype(np.float64), w)
    return unit(acc).astype(F32)


wimp = np.sqrt(IMP + 1)
if ARM == 'expo_est':
    sph('sph + exposure term (estimated)', expo='est')
elif ARM == 'expo_true':
    sph('sph + exposure term (TRUE, oracle)', expo='true')
elif ARM == 'cu':
    sph('sph + c_u outside (has-click rate)', cu=1)
elif ARM == 'expo_cu':
    sph('sph + exposure (est) + c_u', expo='est', cu=1)
elif ARM == 'trueU':
    # true users live in the truth basis: rotate the start vectors into it first (Procrustes), fix beta at truth
    TR = np.load('data/twin_v3/truth.npz'); V0a = align(V8.astype(np.float64), TR['V'].astype(np.float64), wimp).astype(F32)
    sph('ORACLE sph | true users', V0=V0a, ufix=TR['U'].astype(np.float32), warm_w=0.5)
elif ARM.startswith('prior'):
    _, lam, kind = ARM.split('_')      # prior_<lam>_<flat|count>
    sph(f'sph + vMF prior {lam} ({kind})', prior=float(lam), prior_w=kind)
elif ARM == 'beta_true':
    sph('sph, beta fixed 6.89 (truth)', beta_fix=6.89)
elif ARM == 'lr3':
    sph('sph lr 0.003, patience 4', lr=0.003, patience=4)
elif ARM == 'nowarm_sph':
    sph('sph, warm_w 0', warm_w=0.0)
elif ARM == 'warm1_sph':
    sph('sph, warm_w 1.0', warm_w=1.0)
elif ARM == 'shrink':
    Vb = np.load(base_p); n = np.bincount(C[PRE_EV].ravel(), minlength=NI).astype(float)
    ncl = np.bincount(CI, minlength=NI).astype(float)
    for k0 in (20, 80, 300):
        evaluate(Vb, f'base x posterior shrink imp/(imp+{k0})', scale=n / (n + k0))
    for k0 in (2, 8):
        evaluate(Vb, f'base x posterior shrink clk/(clk+{k0})', scale=ncl / (ncl + k0))
elif ARM == 'ftseeds':
    Vs = [project8(run_ft(warm_w=0.5, seed=s)) for s in range(4)]
    for s in range(1, 4):
        a_ = align(Vs[s].astype(np.float64), Vs[0].astype(np.float64), wimp); log(f'ft seed {s} vs 0: cos {(a_ * Vs[0]).sum(1).mean():.4f}')
    Va = avg_aligned(Vs, wimp); np.save(f'{TW_DIR}/r7_V_ftavg4.npy', Va)
    evaluate(Vs[1], 'ft warm seed 1, projected')
    evaluate(Va, 'ft warm, 4-seed aligned average, projected')
    sph('ft 4-seed average + sph', V0=Va)
elif ARM == 'ftavg14':
    # average in the 14-d ft space (aligned), then project
    V14 = [run_ft(warm_w=0.5, seed=s) for s in range(4)]
    ref = V14[0] - V14[0].mean(0); acc = np.zeros(ref.shape)
    for V in V14:
        Vc = V - V.mean(0); acc += align(Vc.astype(np.float64), ref.astype(np.float64), wimp) * np.linalg.norm(Vc, axis=1, keepdims=True)
    evaluate(project8(acc.astype(F32)), 'ft warm, 4-seed avg in 14-d, projected')
elif ARM.startswith('ftep'):
    ep = int(ARM[4:]); evaluate(project8(run_ft(warm_w=0.5, epochs=ep)), f'ft warm epochs {ep}, projected')
elif ARM.startswith('svdk'):
    k = int(ARM[4:]); Vk = run_ft(warm_w=0.5, k=k); evaluate(project8(Vk), f'ft warm K_SVD {k}, projected')
elif ARM == 'sphseeds':
    Vs = [np.load(base_p)]
    for s in (1, 2, 3):
        sf = SphFit(V8, seed=s); Vs.append(sf.fit())
    evaluate(avg_aligned(Vs, wimp), 'sph 4-seed aligned average')
elif ARM == 'svdsk':
    # signed spectral init: clicks minus lam * skips (pre-C4), production normalisations
    lk, lc = np.unique(CU * NI + CI, return_counts=True)
    Xc = sp.csr_matrix((1 + np.log(lc).astype(F32), (lk // NI, lk % NI)), shape=(NU, NI))
    sk = ~Y[PRE_EV]; su = np.repeat(eu[PRE_EV], 10).reshape(-1, 10)[sk]; si = C[PRE_EV][sk]
    kk, kc = np.unique(su * NI + si, return_counts=True)
    Xs = sp.csr_matrix((kc.astype(F32), (kk // NI, kk % NI)), shape=(NU, NI))
    rn = np.asarray(Xc.sum(1)).ravel(); cn = np.asarray(Xc.sum(0)).ravel()
    Dr = sp.diags(1 / np.power(np.maximum(rn, 1), 0.4)); Dc = sp.diags(1 / np.power(np.maximum(cn, 1), 0.35))
    for lam in (0.0, 0.02, 0.05, 0.1):
        X = Dr @ (Xc - lam * Xs) @ Dc
        _, s_, Vt_ = svds(X.astype(np.float64), k=14, random_state=0)
        evaluate(project8(unit((Vt_.T * np.sqrt(s_)).astype(F32))), f'SVD k14 signed, skips lam {lam}, projected')
elif ARM == 'mix':
    # aligned average of different estimators (SVD-projected, ft-projected, sph): do their errors decorrelate?
    Vb = np.load(base_p); Vsvd = project8(PR['Vn'])
    for wsvd in (0.3, 0.5):
        Vm = unit((1 - wsvd) * Vb + wsvd * align(Vsvd.astype(np.float64), Vb.astype(np.float64), wimp)).astype(F32)
        evaluate(Vm, f'sph base + SVD-proj aligned mix w {wsvd}')
else:
    raise SystemExit(f'unknown arm {ARM}')
ram('end')
