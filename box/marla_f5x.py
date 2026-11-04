#!/usr/bin/env python3
"""marla S5 (pre-registered box/MESSAGES.md 18:3x UTC 4 Nov): the NEXT RUNG of Adarsh's SRS5 (scripts_r8/lev3/f5.py @c02cbe49, copied
verbatim below and extended, nothing of the original construction changed):
  SRS5 = STRICT recent-exposure segment x item-group lift: centroids = k-means (KS) on users' decayed (half-life HL days) pre-cut
  impression group mix; each target row's own vector = the user's decayed pre-cut mix + OWN slate's group counts (weight OW), assigned to
  the nearest centroid; labels < cut; shrunk (K 300) log-lift of segment x group CTR over independence.  Modes va | d6 | ev.
Extensions (opt-in, declared):
  * ARM A  item-level refinement (as l22.py's *_i): segment x ITEM click lift shrunk (K2 = 50) toward the segment x group rate, 0 where the
    (segment, item) pair is unseen pre-cut; written as <out>_i.npy.
  * ARM B  finer grid: any item-group file (G = number of groups read from the file, e.g. lev2_nmfg_{mode}_s0_g40.npy) and any KS.
  * SEEDS=0,1,2,3,4 -> one column per k-means seed + the bag = mean of the per-seed VAL-standardised z (z = (col - mean)/sd over the
    rows of that mode), as Adarsh's lev3_SRS5 bag; outputs in the mode's row order (va = pool va_rowidx, d6 = box5_d6_rows, ev = POOL ev_rowid).
  R=<repo root with data/train.npz, data/eval.npz> POOL=adx/pool_rg/pool_r6_rg.npz D6ROWS=<box5_d6_rows.npy> GFILE=<lev2_nmfg_{mode}_s0_g{G}.npy>
  OUT=box/work/s5 python box/marla_f5x.py <mode> <HL> <KS> <OW> [SEEDS=0,1,2,3,4] [ITEM=1]
"""
import os, sys, time
import numpy as np, scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
mode = sys.argv[1]; HL = float(sys.argv[2]); KS = int(sys.argv[3]); OW = float(sys.argv[4])
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]; ITEM = os.environ.get("ITEM", "1") == "1"
R = os.environ.get("R", ".").rstrip("/") + "/"; OUT = os.environ.get("OUT", "box/work/s5"); os.makedirs(OUT, exist_ok=True)
NU, NI = 54456, 50000; CUTS = {"va": 1737676800, "d6": 1737849600, "ev": 1737936000}; day = 86400.; K = 300; K2 = 50


def load(mode):   # = scripts_r8/lev3/common.py load(), with the paths from env
    T = np.load(R + "data/train.npz"); D = {k: T[k] for k in T.keys()}
    D["rts"] = D["e_ts"][D["r_ev"]]; D["y"] = D["r_click"].astype(np.float64)
    cut = CUTS[mode]; D["cut"] = cut; D["pre"] = D["rts"] < cut
    P = np.load(os.environ.get("POOL", R + "adx/pool_rg/pool_r6_rg.npz"), allow_pickle=True)
    if mode == "ev":
        E = np.load(R + "data/eval.npz", allow_pickle=True)
        ix = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}
        perm = np.array([ix[r] for r in P["ev_rowid"].astype(str)]); assert len(np.unique(perm)) == len(perm) == len(E["r_rowid"])
        src, rows = E, perm
    else:
        rows = P["va_rowidx"] if mode == "va" else np.load(os.environ["D6ROWS"]); rows = rows.astype(np.int64); src = T
        assert (D["rts"][rows] >= cut).all()
    e = src["r_ev"][rows]
    return D, dict(u=src["r_user"][rows].astype(np.int64), i=src["r_item"][rows].astype(np.int64), ev=e.astype(np.int64)), rows


D, tg, rows = load(mode); cut = D["cut"]
g = np.load(os.environ["GFILE"]).astype(np.int64); assert g.shape == (NI,); G = int(g.max()) + 1
pre = D["pre"]; pu, pi, pt, py = D["r_user"][pre].astype(np.int64), D["r_item"][pre].astype(np.int64), D["rts"][pre], D["y"][pre]
tu, ti, tev = tg["u"], tg["i"], tg["ev"]; gT = g[ti]
say(f"{mode}: HL {HL} KS {KS} OW {OW} G {G} seeds {SEEDS}; pre rows {pre.sum():,} (max pre ts {pt.max()} < cut {cut}), target rows {len(tu):,}")
Uc = np.asarray(sp.csr_matrix((0.5 ** ((cut - pt) / (HL * day)), (pu, g[pi])), shape=(NU, G)).todense())
has = Uc.sum(1) > 0; Un = Uc[has] / Uc[has].sum(1, keepdims=True)
ue, inv = np.unique(tev, return_inverse=True)
S = np.asarray(sp.csr_matrix((np.ones(len(tev)), (inv, gT)), shape=(len(ue), G)).todense())
eu = np.zeros(len(ue), np.int64); eu[inv] = tu
V = Uc[eu] + OW * S; V = V / V.sum(1, keepdims=True)
gi = g[pi]; cg = np.bincount(gi, weights=py, minlength=G) / np.bincount(gi, minlength=G); cb = py.mean()
tag = f"f5x_h{HL:g}_k{KS}_o{OW:g}_g{G}_{mode}"; cols, cols_i = [], []
for SD in SEEDS:
    km = MiniBatchKMeans(KS, random_state=SD, n_init=3).fit(Un); seg = np.full(NU, -1); seg[has] = km.labels_
    eseg = km.predict(V)
    s_pre = seg[pu]; key2 = s_pre * G + gi
    c2 = np.bincount(key2, weights=py, minlength=KS * G); n2 = np.bincount(key2, minlength=KS * G)
    cs = np.bincount(s_pre, weights=py, minlength=KS) / np.maximum(np.bincount(s_pre, minlength=KS), 1)
    e = np.maximum((cs[:, None] * cg[None, :] / cb).ravel(), 1e-6)
    lf = np.log((c2 + K * e) / (n2 + K)) - np.log(e)
    col = lf[eseg[inv] * G + gT].astype(np.float32); cols.append(col)
    say(f"seed {SD}: sd {col.std():.4f}, agree w/ user seg {(eseg[inv] == seg[tu]).mean():.3f}")
    np.save(f"{OUT}/{tag}_s{SD}.npy", col)
    if ITEM:   # ARM A: segment x item lift shrunk (K2) toward the segment x group rate (l22.py's construction, on SRS5's segments)
        rate_sg = (c2 + K * e) / (n2 + K)
        k3 = s_pre * NI + pi; u3, inv3 = np.unique(k3, return_inverse=True); c3 = np.bincount(inv3, weights=py); n3 = np.bincount(inv3)
        pri3 = rate_sg[(u3 // NI) * G + g[u3 % NI]]; l3 = np.log((c3 + K2 * pri3) / (n3 + K2)) - np.log(pri3)
        tk = eseg[inv] * NI + ti; pp = np.clip(np.searchsorted(u3, tk), 0, len(u3) - 1); hit = u3[pp] == tk
        ci = np.where(hit, l3[pp], 0.0).astype(np.float32); cols_i.append(ci); np.save(f"{OUT}/{tag}_s{SD}_i.npy", ci)
        say(f"  item lift: nonzero {hit.mean():.3f}, sd {ci.std():.4f}")
z = lambda c: (c - c.mean()) / c.std()
bag = np.mean([z(c) for c in cols], 0).astype(np.float32); np.save(f"{OUT}/{tag}_bag.npy", bag); np.save(f"{OUT}/{tag}_rows.npy", rows)
say(f"BAG {tag}: {len(SEEDS)} seeds, sd {bag.std():.4f} -> {OUT}/{tag}_bag.npy (+ _rows.npy, {'pool va' if mode == 'va' else 'box5_d6_rows' if mode == 'd6' else 'POOL ev_rowid'} order)")
if ITEM:
    bi = np.mean([z(c) for c in cols_i], 0).astype(np.float32); np.save(f"{OUT}/{tag}_bag_i.npy", bi); say(f"BAG item-level: sd {bi.std():.4f} -> {OUT}/{tag}_bag_i.npy")
