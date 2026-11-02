"""Check a box candidate CSV against a reference CSV: fm_fmtcheck, row count 529,390, unique rowids, same rowid set as eval.npz,
values strictly in (0,1), Spearman vs the reference (rows matched by rowid), and optionally Spearman vs a local eval score
(eval.npz order). Usage: python3 -I tools/loop/fm_boxcsv_check.py CAND.csv REF.csv [LOCAL_EV.npy]  (run from the repo root)"""
import sys, subprocess, numpy as np, polars as pl
from scipy.stats import spearmanr
cand, ref = sys.argv[1], sys.argv[2]; loc = sys.argv[3] if len(sys.argv) > 3 else None
print(subprocess.run([sys.executable, "tools/loop/fm_fmtcheck.py", cand], capture_output=True, text=True).stdout.strip())
a = pl.read_csv(cand); b = pl.read_csv(ref)
assert a.columns == ["rowid", "predicted_probability"], a.columns
E = np.load("data/eval.npz", allow_pickle=True)["r_rowid"].astype(str)
p = a["predicted_probability"].to_numpy()
print(f"rows {a.height} (want 529390) | unique rowids {a['rowid'].n_unique()} | same set as eval.npz {set(a['rowid'].cast(pl.Utf8).to_list()) == set(E.tolist())}"
      f" | min {p.min():.3g} max {p.max():.6g} in (0,1) {bool((p > 0).all() and (p < 1).all())} | finite {bool(np.isfinite(p).all())}")
m = a.join(b, on="rowid", suffix="_ref")
print(f"Spearman vs {ref}: {spearmanr(m['predicted_probability'], m['predicted_probability_ref'])[0]:.5f} (matched rows {m.height})")
if loc:
    pos = {r: i for i, r in enumerate(a["rowid"].cast(pl.Utf8).to_list())}; s = np.load(loc)
    print(f"Spearman vs local {loc}: {spearmanr(p[[pos[r] for r in E.tolist()]], s)[0]:.6f}")
