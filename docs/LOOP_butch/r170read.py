"""butch R170 read (one command): python r170read.py r170_final_weights.json [box3_gate_log.txt]
Uses butch's local rebuild of P5's blend (blendrep.py; seed-0 bag-16 reproduces box2_PROBE_P5_va exactly) + P5's shipped offsets.
(1) per-member weight shift R170 vs P5 (counts/48) against P5's Caruana seed sd (8 bag-16 seeds, /root/w/bag);
(2) paired bootstrap R170 vs P5 on C4 val, 70 % private-like subsets, B 2000 (NB: P5's weights were fit on all of C4, R170's on C3 + C4,
    so on C4 this read is biased AGAINST R170; it bounds the downside, not the upside);
(3) P(beats P5 on 30 % public) for this change size (partner-style); (4) weight-vector distance in seed-sd units."""
import sys, json, numpy as np
sys.path.insert(0, "/root/w/s")
from blendrep import names, score
from wauc import Sc, subsets, E
from math import erf, sqrt
J = json.load(open(sys.argv[1])); nm = J["names"]; assert sorted(nm) == sorted(names), (set(nm) ^ set(names))
idx = [nm.index(n) for n in names]
wP = np.array(J["w_p5_control_all_c4"], float)[idx]; wR = np.array(J["w_r170_W"], float)[idx]
L = lambda f: np.load(f).astype(np.float64).ravel(); D = "/root/w/dl/"
O = 0.07 * L(D + "fm_f24_va.npy") + 0.02 * L(D + "box3_r102_va.npy") + 0.147 * L(D + "box2_r95m_va.npy") + 0.059 * L(D + "box2_r95d_va.npy") + 0.034 * L(D + "wolf_w6b_va.npy")
p5 = L(D + "box2_PROBE_P5_va.npy"); vP = score(wP) + O; vR = score(wR) + O
print(f"check: rebuilt P5 (json control weights) vs shipped P5_va max |d| {np.abs(vP - p5).max():.2e}")
seeds = np.array([np.mean([np.load(f"/root/w/bag/cnt_{1000 + 16 * s + b}.npy") for b in range(16)], 0) for s in range(8)]) / 48
sd = seeds.std(0, ddof=1); fP, fR = wP / wP.sum(), wR / wR.sum()
print("\nmember                    P5 w   R170 w   shift   seed sd   shift/sd")
flag = []
for i in np.argsort(-np.abs(fR - fP)):
    if fP[i] == 0 and fR[i] == 0: continue
    z = (fR[i] - fP[i]) / max(sd[i], 0.0025)
    if abs(z) > 2: flag.append(names[i])
    print(f"{names[i]:24s} {fP[i]:.4f}  {fR[i]:.4f}  {fR[i] - fP[i]:+.4f}   {sd[i]:.4f}   {z:+.1f}{'  <-- > 2 sd' if abs(z) > 2 else ''}")
dist = np.sqrt(((fR - fP) ** 2).sum()); seedd = np.mean([np.sqrt(((seeds[s] - seeds[0]) ** 2).sum()) for s in range(1, 8)])
print(f"\nweight-vector L2 shift {dist:.4f} vs typical seed-to-seed L2 {seedd:.4f} (ratio {dist / seedd:.1f}); members moved > 2 seed sd: {flag}")
sR, sP = Sc(vR), Sc(vP); one = np.ones(E); d0 = sR.auc(one) - sP.auc(one)
g = np.random.default_rng(3); db = np.array([sR.auc(w) - sP.auc(w) for w in (np.bincount(g.integers(0, E, E), minlength=E).astype(float) for _ in range(500))]); s2 = db.var() * E
d7 = np.array([sR.auc(w) - sP.auc(w) for w in subsets(2000, 0.7, 5)])
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2))); sw = sqrt(s2 / (52939 * .3))
print(f"\nC4 (biased against R170): delta {d0:+.6f} (se {db.std():.6f}); 70 % private-like P(R170 > P5) {(d7 > 0).mean():.3f}, p5 {np.percentile(d7, 5):+.6f}")
print(f"public 30 % noise sd for this change {sw:.6f}; P(beats P5 on public) at true gain g: " + ", ".join(f"{t:+.5f}: {Phi(t / sw):.2f}" for t in (0, 0.00001, 0.00002, 0.00004, 0.00006)) + f"; 80 % needs +{0.8416 * sw:.6f}")
np.save("/root/w/dl/R170_butch_va.npy", vR)
