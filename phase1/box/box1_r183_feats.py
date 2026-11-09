#!/usr/bin/env python3
"""box1 R183 prep (marla 16:51 spec, F1 minus the 8 raw cols, which marla_resid.py builds): K24 cache (141) + rg score frame (277),
aligned to (va) the pool rows adx/pool_rg va_rowidx order, (d6) box5_d6_rows order. Join = box1_r166_union.py (rg rowid -> train index).
Out: box/work/r183/F1k_{va,d6}.npy (float32, NaN = no rg row), F1k_cols.txt, F1k_{va,d6}_R.npy (= the row index each line belongs to)."""
import glob, hashlib, os, numpy as np, polars as pl
os.makedirs("box/work/r183", exist_ok=True)
rid = pl.scan_csv("/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
rmap = dict(zip(rid.to_list(), range(len(rid))))
def rg_frame(f):
    df = pl.read_parquet(f); cols = [c for c in df.columns if c not in ("rowid", "event", "user", "clicked")]
    return np.array([rmap[r] for r in df["rowid"].to_list()], np.int64), df.select(cols).to_numpy().astype(np.float32), cols
def build(tag, pre, rgdir, rows):
    Rk = np.load(f"box/work/k24/{pre}Rva.npy"); Xk = np.load(f"box/work/k24/{pre}Xva.npy", mmap_mode="r")
    pk = {r: k for k, r in enumerate(Rk)}; ik = np.array([pk.get(r, -1) for r in rows]); assert (ik >= 0).all(), f"{tag}: K24 misses rows"
    sf = glob.glob(f"{rgdir}/score_*.parquet"); assert len(sf) == 1, sf
    idx, F, cols = rg_frame(sf[0]); assert F.shape[1] == 277
    pr_ = {r: k for k, r in enumerate(idx)}; ir = np.array([pr_.get(r, -1) for r in rows])
    RG = np.full((len(rows), 277), np.nan, np.float32); RG[ir >= 0] = F[ir[ir >= 0]]
    X = np.hstack([np.asarray(Xk[ik], np.float32), RG]); np.save(f"box/work/r183/F1k_{tag}.npy", X); np.save(f"box/work/r183/F1k_{tag}_R.npy", rows)
    kc = open(f"box/work/k24/{pre}cols.txt" if os.path.exists(f"box/work/k24/{pre}cols.txt") else "box/work/k24/v_cols.txt").read().split()
    print(f"{tag}: {X.shape}, K24 cols {len(kc)}, rg coverage {(ir >= 0).mean():.4f}, md5 {hashlib.md5(open(f'box/work/r183/F1k_{tag}.npy','rb').read()).hexdigest()[:8]}", flush=True)
    return kc + ["rg_" + c for c in cols]
c1 = build("va", "v_", "box/work/r84/ready_val", np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"].astype(np.int64))
c2 = build("d6", "d6_", "box/work/r84/ready_d6", np.load("box/work/walk/d6in/box5_d6_rows.npy").astype(np.int64))
assert c1 == c2 or len(c1) == len(c2); open("box/work/r183/F1k_cols.txt", "w").write("\n".join(c1) + "\n")
