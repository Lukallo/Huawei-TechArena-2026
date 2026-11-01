# Discoverer round 7, lab step 1: evaluator references (truth, noisy truth) and the production baseline on the twin
# (SVD -> softmax ft (warm 0.5) -> 8-sphere projection -> sphere fit), stage by stage.
from r7_fit import *

ram('start')
Vt = W['Vt']
evaluate(Vt, 'ref: truth V')
for c_ in (0.833, 0.843):
    evaluate(noisy_truth(Vt, c_), f'ref: truth + iso noise cos_all {c_}')
evaluate(project8(PR['Vn']), 'stage: SVD k14 init, projected')
V_nw = run_ft(warm_w=0.0); evaluate(project8(V_nw), 'stage: ft (no warm), projected')
V_w = run_ft(warm_w=0.5); V8 = project8(V_w); evaluate(V8, 'stage: ft (warm 0.5), projected')
ram('before sphfit')
sf = SphFit(V8); Vs = sf.fit(); np.save(f'{TW_DIR}/r7_V_base.npy', Vs)
evaluate(Vs, 'BASELINE: ft warm + sphere fit (prod)', extra=dict(dev=sf.best_dev))
ram('end')
