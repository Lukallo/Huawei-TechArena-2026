import sys, numpy as np
sys.path.insert(0, '/home/user/work/hat'); from iia_cols import iia_columns
I = '/home/user/work/in'; O = '/home/user/work/jout'
std = lambda x: ((x - x.mean()) / x.std()).astype(np.float32)
def col(S, Vs):
    xs = []
    for V in Vs:
        V = V.astype(np.float64); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        xs.append(std(iia_columns(V, S, np.zeros(S.shape))['cdm_meansim'].ravel()))
    print('corr b14/r25', np.corrcoef(xs[0], xs[1])[0, 1].round(4)); return std(np.mean(xs, 0))
T = np.load('/home/user/cdev/data/train.npz'); ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']
va = col(T['r_item'][ri].astype(np.int64).reshape(-1, 10), [np.load(f'{I}/wolfin_joint_b14_c4.npz')['V'], np.load(f'{I}/sphfit_c1737676800_k24_r25gb1.npy')])
E = np.load('/home/user/cdev/data/eval.npz'); Se = E['r_item'].astype(np.int64)
assert (np.diff(E['r_ev'].reshape(-1, 10), axis=1) == 0).all() if 'r_ev' in E.files else True
ev = col(Se.reshape(-1, 10), [np.load(f'{I}/wolfin_joint_ev_b14_c7.npz')['V'], np.load(f'{I}/sphfit_c1737936000_k24_r25gb1.npy')])
old = np.load(f'{O}/iia_cdm_meansim_avg_va.npy'); print('va == gated file:', np.abs(va - old).max())
np.save(f'{O}/jules_cdm_va.npy', va); np.save(f'{O}/jules_cdm_ev.npy', ev); print(len(va), len(ev), 'ev mean/std', ev.mean(), ev.std())
