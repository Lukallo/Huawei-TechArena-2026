#!/usr/bin/env python3
"""osprey R61(b): box/box3_famx.py (FEXTRA = G6, unchanged) plus ROWSEL=coldw: training rows whose event has h_len <= COLD_H (default 4)
get weight COLD_W (default 3), all others 1.
ROWSEL=noimpw: rows whose user has no training impression before the row's own block cutoff get weight COLD_W instead. ROWSEL=blkw (BLK_GEO=g): training block b weighted g^(b-1); ROWSEL=dropold: training on blocks >= 2 only (R62).
Tests whether the cold slice is limited by its share of the training rows.
  COLD_W=3 ROWSEL=coldw FEXTRA=... MODE=val DIR=box/work/k24 NAME=... python box/osprey_famcold.py
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "box3_famx.py")).read()
old = "elif ROWSEL:\n    raise SystemExit"
new = ('elif ROWSEL == "coldw":\n'
       '    _T = np.load("data/train.npz"); _hl = np.diff(_T["h_off"])[_T["r_ev"][Rtr]]\n'
       '    _c = _hl <= int(os.environ.get("COLD_H", 4)); wts = np.where(_c, float(os.environ.get("COLD_W", 3)), 1.0).astype(F32)\n'
       '    say(f"  coldw: {_c.mean():.3f} of training rows cold (h_len <= {os.environ.get(\'COLD_H\', 4)}), weight {os.environ.get(\'COLD_W\', 3)}")\n'
       'elif ROWSEL == "noimpw":\n'
       '    _T = np.load("data/train.npz"); _u = _T["r_user"][Rtr].astype(np.int64)\n'
       '    _first = np.full(54456, np.iinfo(np.int64).max); np.minimum.at(_first, _T["e_user"].astype(np.int64), _T["e_ts"])\n'
       '    _c = _first[_u] >= (T0 + blk * DAY); wts = np.where(_c, float(os.environ.get("COLD_W", 3)), 1.0).astype(F32)\n'
       '    say(f"  noimpw: {_c.mean():.3f} of training rows have no pre-cut impressions, weight {os.environ.get(\'COLD_W\', 3)}")\n'
       'elif ROWSEL == "blkw":\n'
       '    _g = float(os.environ.get("BLK_GEO", 1.5)); wts = (_g ** (blk - 1)).astype(F32)\n'
       '    say(f"  blkw: block weights {[round(_g ** (b - 1), 3) for b in range(1, int(blk.max()) + 1)]} (newest highest)")\n'
       'elif ROWSEL == "dropold":\n'
       '    rows = np.flatnonzero(blk > 1); say(f"  dropold: blocks {sorted(set(blk[rows].tolist()))} kept")\n'
       'elif ROWSEL:\n    raise SystemExit')
# box3_famx.py exec's family.py's source after its own patch; patch that source string inside it
assert src.count('src = open(os.path.join(here, "family.py")).read()') == 1
src = src.replace('src = open(os.path.join(here, "family.py")).read()',
                  'src = open(os.path.join(here, "family.py")).read()\nassert src.count(%r) == 1\nsrc = src.replace(%r, %r)' % (old, old, new))
sys.argv[0] = os.path.join(here, "box3_famx.py")
exec(compile(src, os.path.join(here, "box3_famx.py"), "exec"), {"__name__": "__main__", "__file__": os.path.join(here, "box3_famx.py")})
