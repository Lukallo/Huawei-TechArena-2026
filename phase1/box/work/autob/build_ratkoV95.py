#!/usr/bin/env python3
"""ratkoV95 build (box3, Marsellus 03:14). Offsets = P5's offsets - 0.07 f24 + g_swap * jb015bu03 + sum_k g_k * z_k, where each z_k is
standardised with its VAL-side mean / sd (the gate's convention) and that same transform is applied to the ev side; then the pinned
env312 path (bag-16 L33 Caruana over P5's member set, A2 form). The g's are passed in, so they always come from the matching gate run.
  VARIANT=<label> G='{"swap":0.07,"gA5":0.0375,...}' OUT=<csv> python box/work/autob/build_ratkoV95.py
Writes box/work/autob/<VARIANT>/{off_va,off_ev}.npy, the CSV at OUT, build.log, and prints the ev sanity table."""
import json, os, subprocess, sys
import numpy as np
ld = lambda p: np.load(p).astype(np.float64).ravel()
V = os.environ["VARIANT"]; G = json.loads(os.environ["G"]); OUT = os.environ["OUT"]; P = f"box/work/autob/{V}"; os.makedirs(P, exist_ok=True)
rev = np.load("data/eval.npz")["r_ev"]
# (gA5 is box1's clean pre-summed composite box1c_gA5comp; no re-summing here)
SRC = {  # name -> (va, ev, md5 va, md5 ev); CLEAN box1c_* files (box1 03:41), mia 03:44 review
    "gA5": ("box/work/gAc/box1c_gA5comp_dm_va.npy", "box/work/gAc/box1c_gA5comp_dm_ev.npy", "d9b601b4", "ea83b0ab"),   # DAY-DEMEANED i_lastclk part (box1 03:56: eval-day drift fix)
    "anti10": ("box/work/gAc/box1c_anti10_add_va.npy", "box/work/gAc/box1c_anti10_add_ev.npy", "4662c531", "772e28d4"),
    "gF_limpctrW": ("box/work/gAc/box1c_gA_i_limp_x_i_ctr_W_va.npy", "box/work/gAc/box1c_gA_i_limp_x_i_ctr_W_ev.npy", "0cf5e60f", "b5bafc31"),
    "tb14max": ("box/work/gA/box2_gE_tb14max_va.npy", "box/work/gA/box2_gE_tb14max_ev.npy", "80f34c48", "db24024c"),
    "cdm": ("box/work/jules/jules_cdm_va.npy", "box/work/jules/jules_cdm_ev.npy", "4527850c", "30d5b0c2"),
    "L1": ("box/work/L1/box4_L1_va.npy", "box/work/L1/box4_L1_ev.npy", "7fe9af0e", "13dee16c"),
    "J6": ("box/work/jules/n16/box1_j6n16_va.npy", "box/work/jules/n16/box1_j6n16_ev.npy", "d0c6a162", "bf216ed5"),   # Marsellus 12:23: already within-demeaned + std per side -> RAW   # box4 06:54 Fable L1, RAW (no z / winsor), as gated
    "slateatt": ("box/work/vin/vincent_slateatt_va.npy", "box/work/vin/vincent_slateatt_ev.npy", "d8389a53", "21751c36"),
}
for _e in [e for e in os.environ.get("EXTRA_SRC", "").split(";") if e]:   # new model-offset passers (08:06 lane)
    _n, _r = _e.split("=", 1); (_va, _mv), (_ev, _me) = [x.split("@") for x in _r.split(",")]; SRC[_n] = (_va, _ev, _mv, _me)
import hashlib
def md5ok(path, want):
    got = hashlib.md5(open(path, "rb").read()).hexdigest()[:8]; assert got == want, f"md5 {path}: {got} != {want}"; return path
o5v = ld("box/work/box3/probe_p5/off_va.npy"); o5e = ld("box/work/box3/probe_p5/off_ev.npy")
f24v = ld("box/work/box3/c13in/fm_f24_va.npy"); f24e = ld("box/work/box3/c13in/fm_f24_ev.npy")
swv = ld(md5ok("box/work/r151/magpie_f24jb015bu03_va.npy", "06906e8d")); swe = ld(md5ok("box/work/r151/magpie_f24jb015bu03_ev.npy", "716525fe"))
if os.environ.get("NOSWAP"): swv, swe = f24v, f24e; assert G["swap"] == 0.07; print("NOSWAP: f24 kept at 0.07 (Marsellus 04:13)")
if os.environ.get("ZEROTEST"): swv, swe = f24v, f24e; print("ZEROTEST: swap column = f24 itself (G must be {swap: 0.07}) -> must reproduce P5 byte-for-byte")   # oldboy 03:51
offv = o5v - 0.07 * f24v + G["swap"] * swv; offe = o5e - 0.07 * f24e + G["swap"] * swe
print(f"{'comp':12s} {'g':>8s} {'va sd':>6s} {'ev sd':>6s} {'ev mean':>8s} {'ev |within mean|':>16s}")
for k, g in G.items():
    if k == "swap": continue
    base_k, part = (k.rsplit(".", 1) + [""])[:2] if k.endswith((".m", ".w")) else (k, "")
    va, ev = ld(md5ok(SRC[base_k][0], SRC[base_k][2])), ld(md5ok(SRC[base_k][1], SRC[base_k][3]))
    if part:                                                      # = box3_joint_p5 ':split' (mia 07:56 (1)): va events = 10-row blocks, ev by eval r_ev
        mv = np.repeat(va.reshape(-1, 10).mean(1), 10); me = (np.bincount(rev, ev) / np.bincount(rev))[rev]
        va, ev = (mv, me) if part == "m" else (va - mv, ev - me)
    assert len(va) == len(o5v) and len(ev) == len(o5e), (k, len(va), len(ev))
    m, s = va.mean(), va.std(); assert s > 1e-12, f"{k}: zero variance on val (e.g. the within part of an event-level column)"
    zv, ze = (va - m) / s, (ev - m) / s
    RAWC = k in ("L1", "J6")                                          # raw logit-scale lift: added as gated, no transform
    if RAWC: zv, ze = va, ev
    if os.environ.get("WINSOR", "1") == "1" and not RAWC:                      # vincent 03:35: cap at VAL 0.1 / 99.9 pct, same cut on both sides
        lo, hi = np.percentile(zv, [0.1, 99.9]); nv, ne = ((zv < lo) | (zv > hi)).mean(), ((ze < lo) | (ze > hi)).mean()
        zv, ze = np.clip(zv, lo, hi), np.clip(ze, lo, hi); print(f"  winsor {k}: [{lo:+.2f}, {hi:+.2f}] rows clipped va {nv:.4f} ev {ne:.4f}")
    wm = np.abs(np.bincount(rev, ze) / np.bincount(rev)).mean()
    print(f"{k:12s} {g:+8.4f} {zv.std():6.3f} {ze.std():6.3f} {ze.mean():+8.3f} {wm:16.4f}")
    offv += g * zv; offe += g * ze
json.dump(dict(variant=V, g=G, src={k: SRC[k] for k in G if k in SRC}, swap=(("fm_f24 (NOSWAP)",) if os.environ.get("NOSWAP") else ("magpie_f24jb015bu03", "06906e8d", "716525fe")), winsor=os.environ.get("WINSOR", "1"), kept_json=os.environ.get("KEPT_JSON", "box/work/box3/repro/kept_combo14a_local.json")), open(f"{P}/recipe.json", "w"), indent=1)
np.save(f"{P}/off_va.npy", offv); np.save(f"{P}/off_ev.npy", offe)
print(f"increment over P5: sd va {(offv - o5v).std():.4f} ev {(offe - o5e).std():.4f}", flush=True)
if os.environ.get("NOBUILD"): sys.exit(0)
assert not os.environ.get("VA_ONLY"), "VA_ONLY refuses a CSV"
S = "box/box3_build_va_p4.py"   # committed copy of the pinned blend / CSV writer (box2_combo_va.py lineage)
env = dict(os.environ, OFF=f"{P}/off_va.npy:{P}/off_ev.npy:1.0", OMP_NUM_THREADS="1", BAG="16", WRITE=OUT)
with open(f"{P}/build.log", "w") as f:
    subprocess.run(["box/work/box3/env312/v/bin/python", S, f"{P}/out", f"{V}=" + os.environ.get("KEPT_JSON", "box/work/box3/repro/kept_combo14a_local.json")], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
print(open(f"{P}/build.log").read().splitlines()[-2][:200])
