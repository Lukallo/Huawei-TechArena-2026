# Discoverer round 7: real-data references for the light estimator (taste column swapped), VAL_DAY=4.
from r7_common import *
assert WORLD == 'real'
c = C4
evaluate(project8(np.load(f'data/ft_c{c}_k14_r0.4_c0.35_e8.npz')['V']), 'real: ft (no warm) projected')
evaluate(project8(np.load(f'data/ft_c{c}_k14_r0.4_c0.35_e8_w0.5s1t0.npz')['V']), 'real: ft warm projected')
evaluate(np.load(f'data/sphfit_c{c}_k14_prod.npy'), 'real: BASELINE sphfit prod')
