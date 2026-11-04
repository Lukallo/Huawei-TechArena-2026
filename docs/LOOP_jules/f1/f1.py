import numpy as np, pandas as pd
from scipy.stats import rankdata
L = lambda f: np.load(f, allow_pickle=False).astype(np.float64).ravel()
Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); prow = Z['ev_rowid'].astype(str)
E = np.load('/home/user/cdev/data/eval.npz'); erid = E['r_rowid'].astype(str); rev = E['r_ev']
pos = pd.Series(np.arange(len(erid)), index=erid)
p2e = pos.reindex(prow).values.astype(int)            # pool row k -> eval.npz index
csv = pd.read_csv('/home/user/work/p11c/box2_PROBE_P5.csv'); assert (csv['rowid'].values.astype(str) == prow).all()
P5e = np.empty(len(erid)); P5e[p2e] = rankdata(csv['predicted_probability'].values)        # P5 eval ranks in eval.npz order
P5v = rankdata(L('/home/user/work/in/box2_PROBE_P5_va.npy'))
def wc_val(x):
    a, b = x.reshape(-1, 10), P5v.reshape(-1, 10); a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True); return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
_, inv = np.unique(rev, return_inverse=True); cnt = np.bincount(inv)
def wc_ev(x):   # x in eval.npz order
    a = x - (np.bincount(inv, x) / cnt)[inv]; b = P5e - (np.bincount(inv, P5e) / cnt)[inv]; return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
def as_eval(x_pool): out = np.empty_like(x_pool); out[p2e] = x_pool; return out
W = '/home/user/work'
cols = [('L1 (P11c)', f'{W}/p11c/box4_L1_va.npy', f'{W}/p11c/box4_L1_ev.npy', 'eval'), ('cdm (P11c)', f'{W}/p11c/jules_cdm_va.npy', f'{W}/p11c/jules_cdm_ev.npy', 'eval'),
        ('anti10 (P11c)', f'{W}/p11c/box1c_anti10_add_va.npy', f'{W}/p11c/box1c_anti10_add_ev.npy', 'eval'), ('limp x ctr (P11c)', f'{W}/p11c/box1c_gA_i_limp_x_i_ctr_W_va.npy', f'{W}/p11c/box1c_gA_i_limp_x_i_ctr_W_ev.npy', 'eval'),
        ('J6-n16 (P10, anti in B/C)', f'{W}/p10/box1_j6n16_va.npy', f'{W}/p10/box1_j6n16_ev.npy', 'eval'), ('L22B30 (rider)', f'{W}/l22/ex/data/r8/d6/lev2_L22B30_va.npy', f'{W}/l22/ex/data/r8/d6/lev2_L22B30_ev.npy', 'pool'),
        ('SRS5', f'{W}/srs5/ex/data/r8/d6/lev3/lev3_SRS5_va.npy', f'{W}/srs5/ex/data/r8/d6/lev3/lev3_SRS5_ev.npy', 'pool'), ('W6b (P5 off)', f'{W}/in/wolf_w6b_va.npy', f'{W}/in/wolf_w6b_ev.npy', 'eval'),
        ('f24 fm_f24_ev (P5 off)', f'{W}/in/fm_f24_va.npy', f'{W}/in/fm_f24_ev.npy', '?'), ('f24 fm_f24_ev_evrowid', f'{W}/in/fm_f24_va.npy', f'{W}/f1/fm_f24_ev_evrowid.npy', '?'), ('R102 (P5 off)', f'{W}/in/box3_r102_va.npy', f'{W}/f1/box3_r102_ev.npy', '?')]
print(f"{'column':28s} {'declared':8s} {'val wc':>7s} {'ev wc (as eval.npz)':>20s} {'ev wc (as pool)':>16s}  verdict")
for nm, fv, fe, dec in cols:
    v = wc_val(L(fv)); x = L(fe); a = wc_ev(x); b = wc_ev(as_eval(x))
    use = a if dec == 'eval' else (b if dec == 'pool' else max(a, b, key=abs))
    flag = 'FLAG (<1/2 val)' if abs(use) < 0.5 * abs(v) else 'ok'
    print(f'{nm:28s} {dec:8s} {v:+7.3f} {a:+20.3f} {b:+16.3f}  {flag}' + ('' if dec != '?' else f"  (best order: {'eval.npz' if abs(a) >= abs(b) else 'pool'})"))
# r95: values with Rev index
p = L(f'{W}/f1/box5_r95clogit_ev.npy'); R = np.load(f'{W}/f1/box5_r95clogit_Rev.npy'); x = np.empty(len(p)); x[R] = p
pv = L(f'{W}/r170/box5_r95clogit_va.npy'); rv = np.load(f'{W}/r170/box5_r95clogit_Rva.npy'); ri = Z['va_rowidx']; pv = pv[pd.Series(np.arange(len(rv)), index=rv).reindex(ri).values.astype(int)]
print(f"{'r95 (P5 off, Rev-indexed)':28s} {'Rev':8s} {wc_val(pv):+7.3f} {wc_ev(x):+20.3f} {wc_ev(as_eval(x)):+16.3f}")
print('\nEVENT-MEAN corr with P5 event mean (for event-level columns):')
em_v = lambda x: x.reshape(-1, 10).mean(1)
def em_e(x): return np.bincount(inv, x) / cnt
P5ve, P5ee = em_v(P5v), em_e(P5e)
for nm, fv, fe, dec in cols[:4] + [cols[-1]]:
    v = np.corrcoef(em_v(L(fv)), P5ve)[0, 1]; x = L(fe); a = np.corrcoef(em_e(x), P5ee)[0, 1]; b = np.corrcoef(em_e(as_eval(x)), P5ee)[0, 1]
    use = a if dec == 'eval' else (b if dec == 'pool' else max(a, b, key=abs))
    print(f'  {nm:28s} {dec:6s} val {v:+.3f}  ev(as eval.npz) {a:+.3f}  ev(as pool) {b:+.3f}  {"FLAG" if abs(use) < 0.5 * abs(v) else "ok"}')
