"""fm-builder A2: sanity of data/fm_joint_b14_ev.npy vs val, and the fixed one-column combos in eval.npz row order:
  data/fm_a1joint14_ev.npy    = fm_exporesid_ev + 0.105  * cen(j14_ev)   (r6_rg pool)
  data/fm_a1boxjoint14_ev.npy = fm_a1box_ev     + 0.0888 * cen(j14_ev)   (box_auto_2 pool)
cen = centred within each eval event (grouped by r_ev), divided by its sd over all eval rows (fm_d3_common.cen definition).
Also checks the val combo files reproduce with the same definition, and writes the box CSV from the probit-offset column.
"""
import sys, os
R = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, R); sys.path.insert(0, R + "/docs/LOOP_feinmaster/diag")
import numpy as np
from scipy.stats import rankdata
from fm_d3_common import cen, load_a1

E = np.load(f"{R}/data/eval.npz", allow_pickle=True); rev = E["r_ev"]; rid = E["r_rowid"].astype(str)
n = len(rev)


def cen_ev(v):  # by r_ev group, not assuming the layout
    v = np.asarray(v, np.float64); cnt = np.bincount(rev); mu = np.bincount(rev, v) / np.maximum(cnt, 1)
    z = v - mu[rev]; return z / (z.std() + 1e-12)


blk = rev.reshape(-1, 10); print("eval layout: 10-row contiguous blocks per r_ev", bool((blk == blk[:, :1]).all()),
                                  "| events", len(np.unique(rev)), "== blocks", len(blk), "| rows/event all 10", bool((np.bincount(rev) == 10).all()))

# val side
y, ri, blend, s0 = load_a1()
j14va = np.load(f"{R}/data/fm_joint_b14_va.npy"); rva = np.load(f"{R}/data/fm_pool_rva.npy"); assert (rva == ri).all()
for nm, base, g in (("a1joint14", s0, 0.105), ("a1boxjoint14", np.load(f"{R}/data/fm_a1box_va.npy"), 0.0888)):
    f = np.load(f"{R}/data/fm_{nm}_va.npy"); g_hat = float(np.dot(f - base, cen(j14va)) / np.dot(cen(j14va), cen(j14va)))
    print(f"val {nm}: implied g {g_hat:.5f}, max |file - (base + g_hat cen)| {np.abs(f - base - g_hat * cen(j14va)).max():.2e}")

ev = {b: np.load(f"{R}/data/fm_joint_b{b}_ev.npy") for b in (14, 9) if os.path.exists(f"{R}/data/fm_joint_b{b}_ev.npy")}
T = np.load(f"{R}/data/train.npz")
for b, s in ev.items():
    va = np.load(f"{R}/data/fm_joint_b{b}_va.npy")
    print(f"b{b}: eval sd {s.std():.4f} mean {s.mean():+.4f} zeros {np.mean(s == 0):.4f} | val sd {va.std():.4f} mean {va.mean():+.4f} zeros {np.mean(va == 0):.4f}")
    ue = np.unique(E["r_user"]); uz = np.unique(E["r_user"][s == 0]); uz = uz[[np.all(s[E["r_user"] == u] == 0) for u in uz]] if len(uz) < 5000 else uz
    print(f"   eval users {len(ue)}, users with all-zero score (no event/click) {len(uz)} ({len(uz)/len(ue):.4f}); "
          f"val users {len(np.unique(T['r_user'][ri]))}, zero {len(np.unique(T['r_user'][ri][va == 0]))}")

# within-event Spearman j14_ev vs pool ev blend (mapped to eval.npz order via ev_rowid)
POOL = os.environ.get("POOL_R6", os.path.join(os.path.dirname(R), "fm_pool", "pool_r6_rg.npz"))
z = np.load(POOL, allow_pickle=False)
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
rk = lambda v: rankdata(v) / len(v)
pos = {r: i for i, r in enumerate(z["ev_rowid"].tolist())}; idx = np.array([pos[r] for r in rid.tolist()])
bl_ev = rk(sum(w * rk(z[f"ev_{k}"]) for k, w in W0.items()))[idx]
bl_va = rk(sum(w * rk(z[f"va_{k}"]) for k, w in W0.items()))


def wsp(a, b, order=None):
    A = rankdata(a.reshape(-1, 10), axis=1); B_ = rankdata(b.reshape(-1, 10), axis=1)
    A -= A.mean(1, keepdims=True); B_ -= B_.mean(1, keepdims=True); den = np.sqrt((A * A).sum(1) * (B_ * B_).sum(1)); ok = den > 0
    return float(((A * B_).sum(1)[ok] / den[ok]).mean())


assert (np.load(f"{R}/data/fm_pool_rva.npy") == z["va_rowidx"]).all()
for b, s in ev.items():
    print(f"b{b}: within Spearman vs r6_rg blend: eval {wsp(s, bl_ev):.4f} | val {wsp(np.load(f'{R}/data/fm_joint_b{b}_va.npy'), bl_va):.4f}")

j = cen_ev(ev[14]); assert np.allclose(j, cen(ev[14]))  # group-by and block definitions agree
a6 = np.load(f"{R}/data/fm_exporesid_ev.npy"); ab = np.load(f"{R}/data/fm_a1box_ev.npy"); assert len(a6) == len(ab) == n
c6 = a6 + 0.105 * j; cb = ab + 0.08875 * j  # exact val g (logged as 0.0888)
np.save(f"{R}/data/fm_a1joint14_ev.npy", c6); np.save(f"{R}/data/fm_a1boxjoint14_ev.npy", cb)
print(f"within Spearman eval: a1joint14 vs A1 {wsp(c6, a6):.4f} (val {wsp(np.load(f'{R}/data/fm_a1joint14_va.npy'), s0):.4f}); "
      f"a1boxjoint14 vs a1box {wsp(cb, ab):.4f}")
if len(sys.argv) > 1 and sys.argv[1] == "--boxcsv":
    p = rankdata(cb) / (n + 1); assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
    with open(f"{R}/submission_feinmaster_a1boxjoint14.csv", "w", encoding="utf-8", newline="") as f:
        f.write("rowid,predicted_probability\n"); f.writelines(f"{r},{v:.6g}\n" for r, v in zip(rid, p))
    print("wrote submission_feinmaster_a1boxjoint14.csv")
