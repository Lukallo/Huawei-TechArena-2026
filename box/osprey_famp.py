#!/usr/bin/env python3
"""osprey R70p: box/family.py (unchanged on disk) exec'd with patches for twin-supervised training and cross-domain apply.
Common: T / E are read from DIR (DIR/train.npz, DIR/eval.npz) instead of data/ (the cache dirs symlink their own data).
  SOFT=<twin.npz>   training labels = the generator's true click probability p* of each training row (twin.npz 'p', event x slot,
                    rows of DIR/train.npz in r_ev order), objective cross_entropy; boosters saved to SAVE=<dir> with the n* chosen
                    on the twin's own val rows.
  SOFT_Y=1          with SOFT: use the twin's own 0/1 clicks instead of p* (domain-transfer control)
  LOAD=<dir>        no training: the boosters and n* from LOAD are applied to this DIR's val rows (n* NOT re-chosen on its labels).
  MODE=val DIR=... NAME=... SEEDS=1,2 [SOFT=... SAVE=...] [LOAD=...] python box/osprey_famp.py
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "family.py")).read()
P = [('T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))',
      'T = dict(np.load(f"{os.environ[\'DIR\']}/train.npz")); E = dict(np.load(f"{os.environ[\'DIR\']}/eval.npz"))')]
SOFT, SAVE, LOAD = os.environ.get("SOFT", ""), os.environ.get("SAVE", ""), os.environ.get("LOAD", "")
if SOFT:
    P.append(('NMAX, STEP, GROW = int(os.environ.get("NMAX", 600)), 10, 1.42',
              'if os.environ["SOFT"].endswith(".npy"):   # per-row p* already in train.npz row order (box4 format)\n'
              '    _ps = np.load(os.environ["SOFT"]).astype(np.float64); assert len(_ps) == len(T["r_ev"]), "p* rows != train rows"\n'
              '    _ps = T["r_click"].astype(np.float64) if os.environ.get("SOFT_Y") else _ps\n'
              'else:\n'
              '    _tz = np.load(os.environ["SOFT"]); _o = np.argsort(T["r_ev"], kind="stable"); _ps = np.empty(len(_o))\n'
              '    _ps[_o] = (_tz["y"] if os.environ.get("SOFT_Y") else _tz["p"]).ravel().astype(np.float64)\n'
              '    assert np.array_equal(_tz["y"].ravel()[np.argsort(_o)].astype(int), T["r_click"].astype(int)), "p* rows != train rows"\n'
              'ytr = _ps[Rtr].astype(F32); say(f"  SOFT: training labels = p* (mean {ytr.mean():.4f} vs click rate {np.load(f\'{DIR}/{PRE}ytr.npy\').mean():.4f})")\n'
              'NMAX, STEP, GROW = int(os.environ.get("NMAX", 600)), 10, 1.42'))
    P.append(('prm = dict(objective="binary",', 'prm = dict(objective="cross_entropy",'))
    P.append(('            Z[ci, seed] = zz\n', '            Z[ci, seed] = zz; os.makedirs(SAVE_, exist_ok=True); mdl.save_model(f"{SAVE_}/m_{ci}_{seed}.txt")\n'))
    P.append(('NSJ = f"{DIR}/fam_{NAME}_nstar.json"', 'NSJ = f"{DIR}/fam_{NAME}_nstar.json"; SAVE_ = os.environ["SAVE"]'))
    P.append(('    json.dump({str(c): v for c, v in ns.items()}, open(NSJ, "w"))\n',
              '    json.dump({str(c): v for c, v in ns.items()}, open(NSJ, "w")); json.dump({str(c): v for c, v in ns.items()}, open(f"{SAVE_}/nstar.json", "w"))\n'))
if LOAD:
    P.append(('            mdl = lgb.train(prm, dtr, NMAX)\n', '            mdl = lgb.Booster(model_file=f"{os.environ[\'LOAD\']}/m_{ci}_{seed}.txt")\n'))
    P.append(('    ns = {ci: int(GRID[np.argmax([np.mean([roc_auc_score(yte, Z[ci, s][g]) for s in SEEDS]) for g in range(len(GRID))])])\n'
              '          for ci in range(len(BAG_CFGS))}\n',
              '    ns = {int(k): v for k, v in json.load(open(f"{os.environ[\'LOAD\']}/nstar.json")).items()}; say(f"  LOAD: n* from the twin {ns}")\n'))
for o, n in P:
    assert src.count(o) == 1, o[:80]
    src = src.replace(o, n)
sys.argv = [os.path.join(here, "family.py")]
exec(compile(src, "family.py+famp", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
