# R154 files: event-level posterior sd of P(any) under the R151 posterior (jb015bu03), std over own side, one value per row.
import numpy as np
D = 'work_c5/r101/'; O = 'docs/LOOP_magpie/out/'
v = np.sqrt(np.load(D + 'r106_evstats_bua0.3_jbua0.15.npz')['var']); v = (v - v.mean()) / v.std(); va = np.repeat(v, 10).astype(np.float32)
E = np.load('data/eval.npz'); e = np.sqrt(np.load(D + 'r106_evstats_ev_bua0.3_jbua0.15.npz')['var']); e = (e - e.mean()) / e.std()
ev = e[E['r_ev']].astype(np.float32); ev = (ev - ev.mean()) / ev.std(); va = (va - va.mean()) / va.std()
np.save(O + 'magpie_ppsd_va.npy', va.astype(np.float32)); np.save(O + 'magpie_ppsd_ev.npy', ev.astype(np.float32))
print(len(va), len(ev), 'val event mean sd(p) raw', np.sqrt(np.load(D + 'r106_evstats_bua0.3_jbua0.15.npz')['var']).mean().round(4), 'ev', np.sqrt(np.load(D + 'r106_evstats_ev_bua0.3_jbua0.15.npz')['var']).mean().round(4))
