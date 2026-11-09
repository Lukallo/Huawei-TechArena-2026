#!/usr/bin/env python3
"""osprey (box6): box/family.py (unchanged on disk) with a training-population / data-weighting hook, for 'strong but different'
families (laptop 01:45: the WALS lesson, how skips and no-click slates are weighted, is what decorrelated rglgb).
The hook runs right after family.py's ROWSEL block (so ROWSEL='' there) and before its Dataset is built; it edits `rows` / `wts`:
  OSPW=nc:<w>       no-click slates (all 10 labels 0) get weight w, rows of clicked slates 1
  OSPW=skip:<w>     shown-not-clicked rows INSIDE clicked slates get weight w; clicked rows and no-click slates 1
  OSPW=clickonly    train only on slates with a click (choice-only learner; event propensity comes from the init score)
  OSPW=first        train only on each user's first event per training frame (the eval population: first event after the cutoff)
Labels are only read from the training frame (ytr), as family.py already does: no leak.
  OSPW=nc:0.3 MODE=val DIR=box/work/k24 NAME=x SEEDS=1,2 python box/osprey_famw.py
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(root); sys.path.insert(0, root)
src = open("box/family.py").read()
hook = "class Seq(lgb.Sequence):"
assert src.count(hook) == 1
inject = '''_OSPW = os.environ.get("OSPW", "")
if _OSPW:
    assert not ROWSEL, "OSPW and ROWSEL are exclusive"
    _ev = T["r_ev"][Rtr].astype(np.int64)
    assert len(Rtr) % 10 == 0 and (_ev.reshape(-1, 10) == _ev.reshape(-1, 10)[:, :1]).all(), "rows not in 10-row events"
    _y = np.asarray(ytr, np.float64).reshape(-1, 10); _clk_ev = np.repeat(_y.sum(1) > 0, 10)
    _w = np.ones(len(Rtr), F32)
    if _OSPW.startswith("nc:"):
        _w[~_clk_ev] = float(_OSPW[3:]); wts = _w
    elif _OSPW.startswith("skip:"):
        _w[_clk_ev & (np.asarray(ytr) == 0)] = float(_OSPW[5:]); wts = _w
    elif _OSPW == "clickonly":
        rows = np.flatnonzero(_clk_ev)
    elif _OSPW == "first":
        _u = T["r_user"][Rtr].astype(np.int64); _g = blk.astype(np.int64) * 10_000_000 + _u
        _e10 = np.arange(0, len(Rtr), 10); _ts = ets[_e10]
        _o = np.lexsort((_ts, _g[_e10])); _gs = _g[_e10][_o]
        _first = np.zeros(len(_e10), bool); _first[_o[np.r_[True, _gs[1:] != _gs[:-1]]]] = True
        rows = np.flatnonzero(np.repeat(_first, 10))
    else:
        raise SystemExit(f"unknown OSPW {_OSPW}")
    _ww = 1.0 if wts is None else wts[rows]
    say(f"  OSPW {_OSPW}: {len(rows):,} of {len(Rtr):,} training rows, ctr {float(np.average(np.asarray(ytr)[rows], weights=None if wts is None else wts[rows])):.4f}, "
        f"no-click slates {float((~_clk_ev[rows]).mean()):.3f}, mean weight {float(np.mean(_ww)):.3f}")


'''
src = src.replace(hook, inject + hook)
if os.environ.get("OSP_COMPILE_ONLY"):
    compile(src, "family.py+ospw", "exec"); print("PATCH_OK"); sys.exit(0)
sys.argv = [os.path.join(root, "box/family.py")]
exec(compile(src, "family.py+ospw", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
