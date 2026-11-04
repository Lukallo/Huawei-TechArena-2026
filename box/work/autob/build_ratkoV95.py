#!/usr/bin/env python3
"""ratkoV95 build (box3, Marsellus 03:14). Offsets = P5's offsets - 0.07 f24 + g_swap * jb015bu03 + sum_k g_k * z_k, where each z_k is
standardised with its VAL-side mean / sd (the gate's convention) and that same transform is applied to the ev side; then the pinned
env312 path (bag-16 L33 Caruana over P5's member set, A2 form). The g's are passed in, so they always come from the matching gate run.
  VA_ONLY=1 (missing ev columns -> constant placeholder; only the va vector is valid) VARIANT=<label> G='{"swap":0.07,"gA5":0.0375,...}' OUT=<csv> python box/work/autob/build_ratkoV95.py
Writes box/work/autob/<VARIANT>/{off_va,off_ev}.npy, the CSV at OUT, build.log, and prints the ev sanity table."""
import json, os, subprocess, sys
import numpy as np
ld = lambda p: np.load(p).astype(np.float64).ravel()
V = os.environ["VARIANT"]; G = json.loads(os.environ["G"]); OUT = os.environ["OUT"]; P = f"box/work/autob/{V}"; os.makedirs(P, exist_ok=True)
rev = np.load("data/eval.npz")["r_ev"]
gA = {"taste_r25_x_i_lclk_W": 0.025, "taste_r25_x_u_lev_W": 0.0175, "i_lastclk_x_i_lastclk_E": -0.015, "taste_r25_x_u_hc_E": -0.015, "taste_b14_x_h_len_W": 0.005}
SRC = {  # name -> (va, ev) raw files; gA5 is the 5-column composite
    "tb14max": ("box/work/gA/box2_gE_tb14max_va.npy", "box/work/gA/box2_gE_tb14max_ev.npy"),
    "gF_agehlenW": ("box/work/gA/box1_gA_i_age_x_h_len_W_va.npy", "box/work/gA/box1_gA_i_age_x_h_len_W_ev.npy"),
    "gF_limpctrW": ("box/work/gA/box1_gA_i_limp_x_i_ctr_W_va.npy", "box/work/gA/box1_gA_i_limp_x_i_ctr_W_ev.npy"),
    "gF_agehlenE": ("box/work/gA/box1_gA2_T3_i_age_x_h_len_E_va.npy", "box/work/gA/box1_gA2_T3_i_age_x_h_len_E_ev.npy"),
    "slateatt": ("box/work/vin/vincent_slateatt_va.npy", "box/work/vin/vincent_slateatt_ev.npy"),
    "anti10": ("box/work/gA/box1_r153anti10_add_va.npy", "box/work/gA/box1_r153anti10_add_ev.npy"),
}
o5v = ld("box/work/box3/probe_p5/off_va.npy"); o5e = ld("box/work/box3/probe_p5/off_ev.npy")
f24v = ld("box/work/box3/c13in/fm_f24_va.npy"); f24e = ld("box/work/box3/c13in/fm_f24_ev.npy")
swv = ld(os.environ.get("SWAP_VA", "box/work/r151/magpie_f24jb015bu03_va.npy")); swe = ld(os.environ.get("SWAP_EV", "box/work/r151/magpie_f24jb015bu03_ev.npy"))
offv = o5v - 0.07 * f24v + G["swap"] * swv; offe = o5e - 0.07 * f24e + G["swap"] * swe
print(f"{'comp':12s} {'g':>8s} {'va sd':>6s} {'ev sd':>6s} {'ev mean':>8s} {'ev |within mean|':>16s}")
for k, g in G.items():
    if k == "swap": continue
    if k == "gA5":
        va = sum(w * ld(f"box/work/gA/box1_gA_{c}_va.npy") for c, w in gA.items()); ev = sum(w * ld(f"box/work/gA/box1_gA_{c}_ev.npy") for c, w in gA.items())
    else:
        va = ld(SRC[k][0])
        if os.path.exists(SRC[k][1]): ev = ld(SRC[k][1])
        elif os.environ.get("VA_ONLY"): ev = np.full(len(o5e), va.mean()); print(f"  {k}: ev MISSING -> placeholder (VA_ONLY: the CSV is not a submission)")
        else: raise FileNotFoundError(SRC[k][1])
    assert len(va) == len(o5v) and len(ev) == len(o5e), (k, len(va), len(ev))
    m, s = va.mean(), va.std(); zv, ze = (va - m) / s, (ev - m) / s
    if os.environ.get("WINSOR", "1") == "1":                      # vincent 03:35: cap at VAL 0.1 / 99.9 pct, same cut on both sides
        lo, hi = np.percentile(zv, [0.1, 99.9]); nv, ne = ((zv < lo) | (zv > hi)).mean(), ((ze < lo) | (ze > hi)).mean()
        zv, ze = np.clip(zv, lo, hi), np.clip(ze, lo, hi); print(f"  winsor {k}: [{lo:+.2f}, {hi:+.2f}] rows clipped va {nv:.4f} ev {ne:.4f}")
    wm = np.abs(np.bincount(rev, ze) / np.bincount(rev)).mean()
    print(f"{k:12s} {g:+8.4f} {zv.std():6.3f} {ze.std():6.3f} {ze.mean():+8.3f} {wm:16.4f}")
    offv += g * zv; offe += g * ze
np.save(f"{P}/off_va.npy", offv); np.save(f"{P}/off_ev.npy", offe)
print(f"increment over P5: sd va {(offv - o5v).std():.4f} ev {(offe - o5e).std():.4f}", flush=True)
if os.environ.get("NOBUILD"): sys.exit(0)
S = "/tmp/claude-1640962601/-home-dcvetkovic-work-perftest-Huawei-TechArena-2026/de1f8bc8-3142-4fee-af89-958d5674c571/scratchpad/va_p4.py"
env = dict(os.environ, OFF=f"{P}/off_va.npy:{P}/off_ev.npy:1.0", OMP_NUM_THREADS="1", BAG="16", WRITE=OUT)
with open(f"{P}/build.log", "w") as f:
    subprocess.run(["box/work/box3/env312/v/bin/python", S, f"{P}/out", f"{V}=box/work/box3/repro/kept_combo14a_local.json"], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
print(open(f"{P}/build.log").read().splitlines()[-2][:200])
