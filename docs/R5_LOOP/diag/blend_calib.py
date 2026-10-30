# Discoverer round 2: calibrate "blend gain vs rank correlation" on VAL_DAY=4 and check a binormal-noise model.
# Usage (repo root): python docs/R5_LOOP/diag/blend_calib.py
import numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score as AUC
D = 'data/'
R0 = np.load(D + 'pt2tsf20_Rva.npy'); y = np.load(D + 'pt2tsf20_yva.npy')
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
base = lg(np.load(D + 'pt2tsf20_pva_lgb.npy'))
fams = {
    'tsn24_mnl': ('pt2tsn24_Rva', 'pt2tsn24_mnl_tsf_k24_va_seed0', True),
    'tsf24_lgb': ('pt2tsf24_Rva', 'pt2tsf24_pva_lgb', True),
    'tsf14_lgb': ('pt2tsf14_Rva', 'pt2tsf14_pva_lgb', True),
    'wk12_bag': ('pt2wk12_Rva', 'pt2wk12_pva_bag', True),
    'wb_bce': ('pt2wb_Rva', 'pt2wb_bce_warm_k14_va_seed0', True),
    'ovn_nn': ('ovn_Rva', 'ovn_nn_va_seed0', True),
    'ovn_lgb': ('ovn_Rva', 'ovn_pva_lgb', True),
    'c2_lgb': ('c2_Rva', 'c2_pva_lgb', True),
    'v4_lgb': ('pt2tsf20_Rva', 'v4_pva_lgb', True),
    'fm': ('pt2tsf20_Rva', 'fm_val', False),
}
rng = np.random.default_rng(0); half = rng.random(len(y)) < 0.5
a0 = AUC(y, base)
z = lambda s: norm.ppf((rankdata(s) - 0.5) / len(s))
zb = z(base)
d_s = np.sqrt(2) * norm.ppf(a0)
print(f'base tsf20 AUC {a0:.5f}')
print(f"{'family':10s} {'AUC':>8s} {'dAUC':>8s} {'spear':>7s} {'gain':>8s} {'w':>5s} {'pred':>8s}")
rows = []
for k, (rf, pf, isp) in fams.items():
    try:
        R = np.load(D + rf + '.npy'); p = np.load(D + pf + '.npy')
    except Exception as e:
        print(k, 'missing', e); continue
    if len(R) != len(R0) or not (R == R0).all():
        m = dict(zip(R.tolist(), range(len(R))))
        idx = np.array([m.get(r, -1) for r in R0.tolist()])
        if (idx < 0).any(): print(k, 'row mismatch'); continue
        p = p[idx]
    s = lg(p) if isp else p.astype(float)
    a = AUC(y, s); zs = z(s); rho = np.corrcoef(zb, zs)[0, 1]
    sz = (s - s.mean()) / s.std(); bz = (base - base.mean()) / base.std()
    ws = np.linspace(0, 1, 21)
    w = ws[np.argmax([AUC(y[half], ((1 - w) * bz + w * sz)[half]) for w in ws])]
    g = AUC(y[~half], ((1 - w) * bz + w * sz)[~half]) - AUC(y[~half], bz[~half])
    # binormal prediction: equal-variance noise model with truth d_T from the twin (true-generator AUC 0.906)
    rows.append((k, a, a - a0, rho, g, w))
    print(f'{k:10s} {a:8.5f} {a - a0:+8.5f} {rho:7.4f} {g:+8.5f} {w:5.2f}')

# Binormal model: s_k = T + e_k, AUC = Phi(d/sqrt2), d = d_T*sqrt(V/(V+s2)).
dT = np.sqrt(2) * norm.ppf(0.906)          # twin true-generator global AUC
s2 = (dT / d_s) ** 2 - 1                   # noise/truth variance ratio implied by our AUC
def pred(rho, dA=0.0):
    # partner with same noise variance (equal AUC); rho between scores -> noise corr r
    r = (rho * (1 + s2) - 1) / s2
    d = dT / np.sqrt(1 + s2 * (1 + r) / 2)
    return norm.cdf(d / np.sqrt(2)) - a0
print(f'\nbinormal model: noise/truth var ratio {s2:.3f}')
for rho in [0.998, 0.988, 0.975, 0.966, 0.95, 0.93, 0.92, 0.90]:
    print(f'  equal-strength partner rho {rho:.3f}: 50/50 blend gain {pred(rho):+.5f}')
