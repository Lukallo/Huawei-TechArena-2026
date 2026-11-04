# Personal repeat / re-show lifts: does THIS user re-click history items / click re-shown items more than others?
# per pre-cut impression row: hist = (u,i) clicked strictly before the row; seen = (u,i) impressed in an earlier event.
# user lift = shrunk log CTR ratio on such rows vs the global ratio; col = flag(target) * user lift. mode va|d6|ev
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
mode = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__))
D, tg = load(mode); cut = D["cut"]
pre = D["pre"]; pu, pi, pt, py = D["r_user"][pre], D["r_item"][pre], D["rts"][pre], D["y"][pre]
tu, ti = tg["u"], tg["i"]
hu = np.repeat(D["e_user"], np.diff(D["h_off"])); hm = D["h_ts"] < cut
cku = np.r_[hu[hm], pu[py > 0]].astype(np.int64) * NI + np.r_[D["h_item"][hm], pi[py > 0]]; ckt = np.r_[D["h_ts"][hm], pt[py > 0]]
o = np.lexsort((ckt, cku)); cku, ckt = cku[o], ckt[o]; fk, fi = np.unique(cku, return_index=True); fct = ckt[fi]  # first click time per (u,i)
def first_before(k, t, keys, tfirst):
    p = np.clip(np.searchsorted(keys, k), 0, len(keys) - 1); return (keys[p] == k) & (tfirst[p] < t)
pk = pu.astype(np.int64) * NI + pi
hist = first_before(pk, pt, fk, fct)
o2 = np.lexsort((pt, pk)); sk, sfi = np.unique(pk[o2], return_index=True); sft = pt[o2][sfi]  # first impression time
seen = first_before(pk, pt, sk, sft)
tk = tu.astype(np.int64) * NI + ti
thist = first_before(tk, np.full(len(tk), cut), fk, fct); tseen = first_before(tk, np.full(len(tk), cut), sk, sft)
out = {}
for nm, f, tf in (("rep", hist, thist), ("reshow", seen & ~hist, tseen & ~thist)):
    gl = py[f].mean() / py[~f].mean()
    c1 = np.bincount(pu[f], weights=py[f], minlength=NU); n1 = np.bincount(pu[f], minlength=NU)
    c0 = np.bincount(pu[~f], weights=py[~f], minlength=NU); n0 = np.bincount(pu[~f], minlength=NU)
    r0 = (c0 + 20 * py[~f].mean()) / (n0 + 20); A = 10
    r1 = (c1 + A * r0 * gl) / (n1 + A)
    ul = np.log(r1 / (r0 * gl))
    out[nm + "_ulift"] = np.where(tf, ul[tu], 0.0)
    print(nm, "global lift", gl, "pre frac", f.mean(), "target frac", tf.mean(), flush=True)
for k, v in out.items(): v = np.asarray(v, np.float32); out[k] = v; print(k, "sd", v.std(), flush=True)
np.savez(os.path.join(H, f"f4_{mode}.npz"), **out)
