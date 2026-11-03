import sys, numpy as np
sys.argv = ['x']
src = open('tools/loop/mg_r8_items.py', encoding='utf-8').read().split("if ARM == 'post':")[0]
g = {}; exec(compile(src, 'r8', 'exec'), g)
unit, V0, usum, Y, C, pre, eu, NI, key, ci, cu = (g[k] for k in 'unit V0 usum Y C pre eu NI key ci cu'.split())
U = unit(usum(V0)); Sc = np.zeros((NI, 8)); np.add.at(Sc, ci, U[cu])
A = unit(np.load('work_c5/sphfit_c1737676800_k24_avgsals.npy').astype(float))
for k0 in (0.5, 1.0, 2.0):
    np.save(f'work_c5/r8_post_k{k0:g}_a0.npy', unit(k0 * V0 + Sc).astype(np.float32))
for k0 in (2.0, 5.0):
    np.save(f'work_c5/r8_postavg_k{k0:g}.npy', unit(k0 * A + Sc).astype(np.float32))
print('ok')
