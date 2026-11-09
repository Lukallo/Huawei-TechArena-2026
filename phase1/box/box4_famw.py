#!/usr/bin/env python3
"""box4 R61b: box/box3_famx.py (FEXTRA columns) + COLD-USER TRAINING-ROW WEIGHTS for box/family.py (unchanged otherwise).
RW=hlen:k   w = 1 + k * [h_len <= 4 at the row's event]           (h_len = diff(h_off)[r_ev], as box3's r3 / box5's eval)
RW=noimp:k  w = 1 + k * [user has no train impressions < the row's block cutoff c_d]
Weights multiply family.py's own wts (None unless ROWSEL); training rows only, nothing changes at scoring. Without RW = box3_famx.
  RW=hlen:3 FEXTRA=box/work/box4_g6x_val.npz MODE=val DIR=box/work/k24 NAME=box4_k24g6w_h3 SEEDS=1,2 python box/box4_famw.py
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "family.py")).read()
hook = 'if int(os.environ.get("EXPO_ONLY", 0)):'
assert src.count(hook) == 1
inject = '''_FX = os.environ.get("FEXTRA", "")
if _FX:
    _z = np.load(_FX)
    assert str(_z["mode"]) == MODE and np.array_equal(_z["Rtr"], Rtr) and np.array_equal(_z["Rte"], Rte), "FEXTRA rows != cache rows"
    Ftr = np.hstack([Ftr, _z["Ftr"]]); Ate = np.hstack([Ate, _z["Ate"]]); names = names + [str(x) for x in _z["names"]]
    say(f"FEXTRA {_FX}: +{_z['Ftr'].shape[1]} columns -> {len(names)}")
'''
src = src.replace(hook, inject + hook)
hook2 = "class Seq(lgb.Sequence):"
assert src.count(hook2) == 1
inject2 = '''_RW = os.environ.get("RW", "")
if _RW:
    _kind, _k = _RW.split(":"); _k = float(_k)
    if _kind == "hlen":
        _flag = np.diff(T["h_off"])[T["r_ev"][Rtr]] <= 4
    elif _kind == "noimp":
        _ru = T["r_user"].astype(np.int64); _o = np.lexsort((r_ts, _ru)); _key = _ru[_o] * (1 << 31) + (r_ts[_o] - T0 + 10 * DAY)
        _u = T["r_user"][Rtr].astype(np.int64); _c = T0 + blk * DAY
        _flag = (np.searchsorted(_key, _u * (1 << 31) + (_c - T0 + 10 * DAY)) - np.searchsorted(_key, _u * (1 << 31))) == 0
    else:
        raise SystemExit(f"unknown RW {_RW}")
    _w = (1.0 + _k * _flag).astype(F32)
    wts = _w[rows] if wts is None else (wts * _w[rows]).astype(F32)
    say(f"  RW {_RW}: flagged {_flag.mean():.4f} of training rows (pos rate flagged {ytr[_flag].mean():.4f} vs {ytr[~_flag].mean():.4f}); "
        f"weight share of flagged {(_w[_flag].sum() / _w.sum()):.4f}")

'''
src = src.replace(hook2, inject2 + hook2)
sys.argv = [os.path.join(here, "family.py")]
exec(compile(src, "family.py+extra+rw", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
