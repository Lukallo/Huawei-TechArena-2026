import sys, numpy as np
exec(open('ro5.py').read().split("print('remove-one deltas")[0].replace("ov, gv = side('va', J.y, lambda tr: restv, Pv)", "").replace("o6, g6 = side('d6', y6, rA, P6)", ""))
full_v = z(sum(g[p] * Pv[p] for p in parts)); full_6 = z(sum(g[p] * P6[p] for p in parts))
CV = [full_v, z(L('/home/user/work/in/box2_gE_tb14max_va.npy')), z(L('box1c_gA_i_limp_x_i_ctr_W_va.npy')), z(L('box1c_anti10_add_va.npy')), z(L('/home/user/work/jout/jules_cdm_va.npy'))]
C6 = [full_6, z(L('box2_tb14max_d6.npy')), z(L('box1c_gA_i_limp_x_i_ctr_W_d6.npy')), z(L('box1c_anti10_add_d6.npy')), z(L('/home/user/work/jout/jules_cdm_meansim_d6.npy'))]
names = ['gA5c', 'tb14max', 'ilimp', 'anti10c', 'cdm']; GG = np.round(np.arange(-0.04, 0.0801, 0.0025), 4)
def fit(base, C, y, tr, init):
    w = list(init)
    for _ in range(2):
        for j in range(len(C)):
            w[j] = max(GG, key=lambda v: A(y[tr], (base + sum((v if i == j else w[i]) * C[i] for i in range(len(C))))[tr]))
    return w
init = [0.0375, 0.0125, 0.0125, 0.0175, -0.0125]
dv = []; ws = []
for tr in halves(len(J.y) // 10):
    te = ~tr; w = fit(J.P5, CV, J.y, tr, init); s = J.P5 + sum(w[i] * CV[i] for i in range(5)); dv.append(A(J.y[te], s[te]) - A(J.y[te], J.P5[te])); ws.append(w)
dv = np.array(dv); print(f'VAL P7 (all 5 g refit per half) vs P5: {dv.mean():+.7f} [{" ".join(f"{x*1e6:.1f}" for x in dv)}]e-6 conf {dv[2:].mean():+.7f}; g per half {ws}', flush=True)
fx = [A(J.y[~tr], (J.P5 + sum(init[i] * CV[i] for i in range(5)))[~tr]) - A(J.y[~tr], J.P5[~tr]) for tr in halves(len(J.y) // 10)]
print(f'VAL P7 fixed g {init}: {np.mean(fx):+.7f} [{" ".join(f"{x*1e6:.1f}" for x in fx)}]e-6')
d6 = []; ws6 = []
for tr in halves(len(y6) // 10):
    te = ~tr; g3 = [0.0] * 3
    for _ in range(2):
        for j in range(3):
            g3[j] = max(GA, key=lambda v: A(y6[tr], (b0 + sum((v if i == j else g3[i]) * Fd[i] for i in range(3)))[tr]))
    a = b0 + sum(g3[i] * Fd[i] for i in range(3)); w = fit(a, C6, y6, tr, init); s = a + sum(w[i] * C6[i] for i in range(5))
    d6.append(A(y6[te], s[te]) - A(y6[te], a[te])); ws6.append(w)
d6 = np.array(d6); print(f'D6 B(A + P7 adds, g refit) − A: {d6.mean():+.7f} [{" ".join(f"{x*1e6:.1f}" for x in d6)}]e-6 conf {d6[2:].mean():+.7f}; g per half {ws6}')
fx6 = []
for tr in halves(len(y6) // 10):
    te = ~tr; g3 = [0.0] * 3
    for _ in range(2):
        for j in range(3):
            g3[j] = max(GA, key=lambda v: A(y6[tr], (b0 + sum((v if i == j else g3[i]) * Fd[i] for i in range(3)))[tr]))
    a = b0 + sum(g3[i] * Fd[i] for i in range(3)); s = a + sum(init[i] * C6[i] for i in range(5)); fx6.append(A(y6[te], s[te]) - A(y6[te], a[te]))
print(f'D6 B(A + P7 adds at FIXED val g) − A: {np.mean(fx6):+.7f} [{" ".join(f"{x*1e6:.1f}" for x in fx6)}]e-6')
