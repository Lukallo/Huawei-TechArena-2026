"""butch independent reader: python reader.py CAND_va.npy [ROWS_va.npy] [BASE=ray|p5]
Offset-ADD of the (std) column on RAY's val side (probit-rank of 0.6 rank(P5) + 0.4 rank(P9)); g picked on the train half from a grid,
house halves rng 0 (select {0,1} / confirm {2,3}); legs std / delay (vincent 0cdf0336) / activity (butch_actw4d); per-h_len-bucket deltas;
event-shuffle cost (column permuted across events, within-event pattern kept, 4 perms, same pick/read) -> net; confirm-half bootstrap P;
public P(beats base) for the chosen g."""
import sys, os; sys.path.insert(0, "/root/w/s")
import numpy as np, pandas as pd
from math import erf, sqrt
from scipy.stats import rankdata
from scipy.special import ndtri
from wauc import Sc, E
L = lambda f: np.load(f).astype(np.float64).ravel(); u = lambda v: rankdata(v) / len(v)
base = os.environ.get("BASE", "bl22")
s = {"ray": lambda: ndtri(rankdata(0.6 * u(L("/root/w/dl/box2_PROBE_P5_va.npy")) + 0.4 * u(L("/root/w/cand/box2_PROBE_P9_va.npy"))) / (E * 10 + 1)), "p5": lambda: L("/root/w/dl/box2_PROBE_P5_va.npy"), "bl22": lambda: L("/root/w/dl/box5_BL22_va.npy")}[base]() if not base.endswith(".npy") else L(base)
c = L(sys.argv[1])
if len(sys.argv) > 2 and sys.argv[2] != "-":   # remap to pool va order
    vri = np.load("/root/w/c14a_vri.npy") if os.path.exists("/root/w/c14a_vri.npy") else np.load("/root/w/dl/c14a/va_rowidx.npy")
    r = np.load(sys.argv[2]); c = c[pd.Series(np.arange(len(r)), index=r).reindex(vri).values.astype(int)]
assert len(c) == len(s) and np.isfinite(c).all(), (len(c), len(s))
c = (c - c.mean()) / c.std(); c = ndtri(np.clip(c, -9, 9) * 0 + rankdata(c) / (len(c) + 1)) if os.environ.get("RANKZ") else c
T = np.load("/root/w/dl/data_npz/data/train.npz"); Z = np.load("/root/w/yva.npz")
ev = Z["ev"].reshape(-1, 10)[:, 0]; hb = np.digitize(np.diff(T["h_off"])[ev], [1, 3, 6, 15])
dw = L("/root/w/dl/vincent_delayw_va.npy")[::10]; aw = L("/root/w/butch_actw4d_fine_va.npy")[::10]
G = [float(x) for x in os.environ.get("GRID", "-0.06,-0.04,-0.03,-0.02,-0.01,0,0.01,0.02,0.03,0.04,0.06,0.08").split(",")]
rng = np.random.default_rng(0); halves = []
for rep in range(2): h = rng.random(E) < 0.5; halves += [h, ~h]
def read(col):
    sc = {g: Sc(s + g * col) for g in G}; out = {k: [] for k in ("std", "delay", "act")}; gs = []
    for k in range(4):
        tr = halves[k].astype(float); te = ~halves[k]; g = max(G, key=lambda g: sc[g].auc(tr)); gs.append(g)
        for leg, w in (("std", te.astype(float)), ("delay", te * dw), ("act", te * aw)): out[leg].append(sc[g].auc(w) - sc[0].auc(w))
    return out, gs, sc
out, gs, sc = read(c)
print(f"REAL: g picked {gs} | " + " | ".join(f"{k} sel [{v[0]*1e6:+.1f} {v[1]*1e6:+.1f}] conf [{v[2]*1e6:+.1f} {v[3]*1e6:+.1f}]" for k, v in out.items()) + " e-6", flush=True)
cost = []
for p in range(4):
    cp = c.reshape(-1, 10)[np.random.default_rng(500 + p).permutation(E)].ravel(); o, g_, _ = read(cp); cost.append(np.mean(o["std"][2:]))
print(f"event-shuffle cost (confirm mean, 4 perms): {np.round(np.array(cost)*1e6, 1)} -> mean {np.mean(cost)*1e6:+.1f}e-6; NET confirm {(np.mean(out['std'][2:]) - np.mean(cost))*1e6:+.1f}e-6", flush=True)
# confirm-half bootstrap with each confirm half's own g
rb = np.random.default_rng(1); bs = []
for _ in range(500):
    tot = 0
    for k in (2, 3):
        e = np.flatnonzero(~halves[k]); w = np.bincount(rb.choice(e, len(e)), minlength=E).astype(float); tot += sc[gs[k]].auc(w) - sc[0].auc(w)
    bs.append(tot / 2)
bs = np.array(bs); print(f"confirm boot P {np.mean(bs > 0):.3f} p10 {np.percentile(bs, 10)*1e6:+.1f}e-6")
gm = float(np.median(gs)); full = Sc(s + gm * c); one = np.ones(E); a0 = sc[0].auc(one)
print("per h_len bucket (0/1-2/3-5/6-14/15+) at median g:", [round((full.auc((hb == b).astype(float)) - sc[0].auc((hb == b).astype(float))) * 1e6, 1) for b in range(5)], "e-6")
g2 = np.random.default_rng(3); db = np.array([full.auc(w) - sc[0].auc(w) for w in (np.bincount(g2.integers(0, E, E), minlength=E).astype(float) for _ in range(300))])
s2 = db.var() * E; sw = sqrt(s2 / (52939 * 0.3)); d0 = full.auc(one) - a0; Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
print(f"full-val delta at g {gm}: {d0*1e6:+.1f}e-6; public noise sd {sw*1e6:.1f}e-6; P(beats {base} on public) at full / half val gain: {Phi(d0/sw):.2f} / {Phi(d0/2/sw):.2f}")
