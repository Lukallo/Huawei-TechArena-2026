import sys, numpy as np
sys.path.insert(0, '/home/user/work/hat'); from iia_cols import iia_columns
O = '/home/user/work/jout'; I = '/home/user/work/in'
T = np.load('/home/user/cdev/data/train.npz'); PZ = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = PZ['va_rowidx']
S = T['r_item'][ri].astype(np.int64).reshape(-1, 10)
P5 = np.load(f'{I}/box2_PROBE_P5_va.npy').astype(np.float64).reshape(-1, 10); b = P5 - P5.mean(1, keepdims=True)
VS = {'b14': np.load(f'{I}/wolfin_joint_b14_c4.npz')['V'], 'r25': np.load(f'{I}/sphfit_c1737676800_k24_r25gb1.npy')}
std = lambda x: ((x - x.mean()) / x.std()).astype(np.float32)
acc = {}
for vn, V in VS.items():
    V = V.astype(np.float64); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    for lam in (0.25, 0.5, 0.75):
        for phi in (0.5, 1.0, 2.0):
            if lam != 0.5 and phi != 1.0: continue
            C = iia_columns(V, S, b, lam_pcl=lam, phi=phi)
            keys = ['pcl_logratio'] if phi == 1.0 and lam != 0.5 else (['gps_phi'] if lam == 0.5 and phi != 1.0 else ['sim_better', 'sim_worse', 'gps_phi', 'pcl_logratio', 'cdm_meansim', 'mmr_maxsim'])
            for k in keys:
                nm = f'{k}' + (f'_l{lam:g}' if k == 'pcl_logratio' else '') + (f'_p{phi:g}' if k == 'gps_phi' else '')
                x = std(C[k].ravel()); np.save(f'{O}/iia_{nm}_{vn}_va.npy', x); acc.setdefault(nm, []).append(x)
for nm, xs in acc.items():
    a = np.mean(xs, 0); np.save(f'{O}/iia_{nm}_avg_va.npy', std(a)); print(nm, 'corr b14/r25', np.corrcoef(xs[0], xs[1])[0, 1].round(3))
