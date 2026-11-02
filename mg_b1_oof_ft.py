#!/usr/bin/env python3
"""loop-magpie B1 (docs/LOOP_magpie/BIGSTEP.md §2 B1): out-of-fold full-window item vectors for the TRAINING frames.

RULE FLAG: the arm's training rows use labels AFTER their own cutoff (other events before the split end; never the
row's own event's fold, never a val/eval label). That crosses the team's self-imposed "labels strictly before each
row's cutoff" rule for training rows. This is a pre-test MEASUREMENT only: no final/eval build may run without Luka's
explicit OK (pipeline.py refuses FT_OOF in final mode unless B1_LUKA_OK=1).

  # one OOF fit = build_ft.py <day> (plain fine-tune, FT_LOGW=0) with fold f's clicks and slate examples removed
  DATA_DIR=W K_SVD=14 FT_EPOCHS=8 B1_MODE=event python mg_b1_oof_ft.py fit 4 <f>   # -> W/mg_oof<f>_c{C4}_k14_r0.4_c0.35_e8.npz
  DATA_DIR=W K_SVD=14 FT_EPOCHS=8 B1_MODE=user  python mg_b1_oof_ft.py fit 4 <f>   # -> W/mg_oofu<f>_...
  # hook equivalence check on a few thousand events of one training frame + the val frame (prints HOOK_OK)
  DATA_DIR=W VAL_DAY=4 FT_OOF=mg_oof <pipeline flags> python mg_b1_oof_ft.py hookcheck 3 4000
  # sanity row: the val frame (c = split end) built with the ft vectors of an earlier cutoff, saved as {pre}Xva.npy
  DATA_DIR=W VAL_DAY=4 FT_VALSWAP=<c'> CACHE_PRE=b1s_ <pipeline flags> python mg_b1_oof_ft.py valframe

Folds (B1_NFOLD=5): event mode = train event index % 5 over all train events before the cut; user mode = users hashed
into 5 folds (rng seed B1_USEED), a fold's fit excludes all its users' events. What fold f's fit removes:
  - slate examples (fine-tune events) of fold f;
  - click-log entries (pipeline.L_*, keyed (user, item, minute) as build_click_log) that ARE fold f's clicked train
    rows; user mode also every click-log entry of fold f's users with T0 <= ts < cut (their unlogged clicks in the
    window; their warm-up clicks before T0 stay, as in every as-of-c fit);
  - the same keys inside the 20-click histories of the remaining events (the fine-tune's user context), so a fold-f
    label cannot re-enter through a later event's history;
  - the SVD init is fitted on the remaining click log < cut (as build_ft.py on L[:k]).
Everything at or after the cut (val/eval labels) is never read: all inputs are asserted < cut.
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

CMD = sys.argv[1] if len(sys.argv) > 1 else ""
ARGS = sys.argv[2:]
sys.argv = sys.argv[:1]
import pipeline as P  # noqa: E402
from softmax_ft import finetune  # noqa: E402

T, NI, NU = P.T, P.NI, P.NU
log = P.log
FLAG = ("RULE FLAG (B1): OOF training rows use labels after their own cutoff (never their own event's fold, never "
        "val/eval labels); crosses the team's leak rule for training rows; measurement only, no final without Luka's OK")


def pk(u, i, ts, m0):
    """(user, item, minute) packed as pipeline.build_click_log does."""
    return ((u.astype(np.int64) * NI + i.astype(np.int64)) << 17) | (ts.astype(np.int64) // 60 - m0)


def fit(day, f):
    mode = os.environ.get("B1_MODE", "event"); nf = int(os.environ.get("B1_NFOLD", 5))
    pre_ = os.environ.get("B1_PREFIX", "mg_oof" if mode == "event" else "mg_oofu")
    assert mode in ("event", "user") and 0 <= f < nf
    assert P.FT_LOGW == 0 and not P.USE_WARM and P.FT_SEED == 0, "B1: plain fine-tune only (FT_LOGW=0, no WARM/FT_SEED)"
    cut = int(P.T0 + day * P.DAY)
    path = f"{P.DATA}/{pre_}{f}_c{cut}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}.npz"
    if os.path.exists(path):
        log(f"exists: {path}"); return
    log(FLAG)
    nE = len(T["e_ts"]); pre = T["e_ts"] < cut
    if mode == "event":
        fold_all = np.arange(nE) % nf
    else:
        uf = np.random.default_rng(int(os.environ.get("B1_USEED", 0))).integers(0, nf, NU)
        fold_all = uf[T["e_user"]]
    ev_fold = np.where(pre, fold_all, -1).astype(np.int8)
    out_ev = ev_fold == f
    m0 = int(P.L_ts.min()) // 60
    # clicks to remove
    rm_r = (T["r_click"] == 1) & out_ev[T["r_ev"]]
    rkeys = np.unique(pk(T["r_user"][rm_r], T["r_item"][rm_r], T["r_ts"][rm_r], m0))
    Lkey = pk(P.L_u, P.L_i, P.L_ts, m0)
    rmL = np.isin(Lkey, rkeys)
    nfound = int(rmL.sum())
    assert nfound == len(rkeys), f"{len(rkeys) - nfound} fold-{f} clicked rows missing from the click log"
    if mode == "user":
        rmL |= (uf[P.L_u] == f) & (P.L_ts >= P.T0) & (P.L_ts < cut)
    keepL = (P.L_ts < cut) & ~rmL
    rm_keys = np.unique(Lkey[rmL])
    log(f"B1 fit {mode} fold {f}/{nf} cut={cut}: fold events {int(out_ev.sum()):,} of {int(pre.sum()):,} before the cut; "
        f"click log < cut {int((P.L_ts < cut).sum()):,} -> {int(keepL.sum()):,} "
        f"(removed {int((rmL & (P.L_ts < cut)).sum()):,}; fold clicked rows {int(rm_r.sum()):,} -> keys {len(rkeys):,})")
    assert (P.L_ts[keepL] < cut).all()
    # SVD init on the remaining click log (build_ft.py on L[:k])
    lk, lc, _ = P.count_keys(P.L_u[keepL].astype(np.int64) * NI + P.L_i[keepL])
    X = sp.csr_matrix((np.ones(len(lk), P.F32) + np.log(lc), ((lk // NI), (lk % NI))), shape=(NU, NI))
    rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), P.SVD_ROW)) @ X
    cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), P.SVD_COL))
    _, s_, Vt_ = svds(X.astype(np.float64), k=P.K_SVD, random_state=0)
    Ve = (Vt_.T * np.sqrt(s_)).astype(P.F32)
    Vn = Ve / (np.linalg.norm(Ve, axis=1, keepdims=True) + 1e-9)
    del X
    # fine-tune examples: clicked train events before the cut, not in fold f (pipeline.get_ft's plain path)
    o = np.argsort(T["r_ev"], kind="stable")
    items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
    tr = np.where(pre & (y_by_ev.max(1) == 1) & ~out_ev)[0]
    H, HT, _ = P.padded_hist(T, tr)
    ok = H >= 0
    assert (HT[ok] < cut).all()
    hk = pk(np.broadcast_to(T["e_user"][tr][:, None], H.shape)[ok], H[ok], HT[ok], m0)
    drop = np.isin(hk, rm_keys)
    Hv = H[ok]; Hv[drop] = -1; H[ok] = Hv
    log(f"  fine-tune: {len(tr):,} slate examples (all-data path would use "
        f"{int((pre & (y_by_ev.max(1) == 1)).sum()):,}); history entries masked {int(drop.sum()):,} of {int(ok.sum()):,}")
    V, b = finetune(Vn, items_by_ev[tr], y_by_ev[tr].argmax(1), H, epochs=P.FT_EPOCHS, log=log)
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, V=V, b=b, ev_fold=ev_fold, fold=f, nfold=nf, cut=cut, mode=mode,
             n_tr=len(tr), n_rm_log=int((rmL & (P.L_ts < cut)).sum()), n_rm_hist=int(drop.sum()))
    os.replace(tmp, path)
    log(f"B1 OOF vectors -> {path}")


def hookcheck(dayf, nev):
    """Build nev events of the training frame at c = day dayf twice: through the FT_OOF hook and through the normal
    path. Non-taste columns must match, taste columns must differ, rows/labels identical. Then the split-end frame on
    500 val events: with FT_OOF it must be byte-identical to the normal path; with FT_VALSWAP it must differ."""
    assert P.FT_OOF, "set FT_OOF"
    split = int(P.T0 + int(os.environ.get("VAL_DAY", 4)) * P.DAY); c = int(P.T0 + dayf * P.DAY)
    P._SPLIT_END = split
    evs = P.first_events(c, split)[:nev]
    X1, y1, r1, cols = P.build(c, T, evs, True)
    keep = P.FT_OOF; P.FT_OOF = ""
    X0, y0, r0, cols0 = P.build(c, T, evs, True)
    P.FT_OOF = keep
    assert cols == cols0 and np.array_equal(r0, r1) and np.array_equal(y0, y1)
    diff = [nm for j, nm in enumerate(cols) if not np.array_equal(X0[:, j], X1[:, j], equal_nan=True)]
    nontaste = [nm for nm in NONTASTE if nm in cols]
    bad = [nm for nm in nontaste if nm in diff]
    taste = [nm for nm in cols if nm.startswith(("ft_", "sph_", "post"))]
    log(f"hookcheck c=day{dayf}: {len(evs):,} events, {len(cols)} cols, {len(diff)} differ: {diff}")
    for nm in bad:
        j = cols.index(nm); log(f"  NON-TASTE column differs: {nm} max |d| {np.nanmax(np.abs(X0[:, j] - X1[:, j])):.3g}")
    ok_train = not bad and any(nm in diff for nm in taste)
    vevs = P.first_events(split, P.T0 + 7 * P.DAY)[:500]
    V1 = P.build(split, T, vevs, True)[0]
    P.FT_OOF = ""; V0 = P.build(split, T, vevs, True)[0]; P.FT_OOF = keep
    ok_val = np.array_equal(V0, V1, equal_nan=True)
    log(f"hookcheck val frame (500 events): FT_OOF identical to the normal path: {ok_val}")
    ok_swap = True
    if os.environ.get("HOOKCHECK_SWAP"):
        P.FT_VALSWAP = int(os.environ["HOOKCHECK_SWAP"]); P.FT_OOF = ""
        V2 = P.build(split, T, vevs, True)[0]; P.FT_VALSWAP = 0; P.FT_OOF = keep
        ok_swap = not np.array_equal(V0, V2, equal_nan=True)
        log(f"hookcheck FT_VALSWAP={os.environ['HOOKCHECK_SWAP']}: val frame differs (expected True): {ok_swap}")
    print("HOOK_OK" if (ok_train and ok_val and ok_swap) else "HOOK_FAILED", flush=True)
    if not (ok_train and ok_val and ok_swap):
        sys.exit(1)


def valframe():
    assert P.FT_VALSWAP and not P.FT_OOF
    split = int(P.T0 + int(os.environ.get("VAL_DAY", 4)) * P.DAY); P._SPLIT_END = split
    pre_ = os.environ.get("CACHE_PRE", "b1s_")
    evs = P.first_events(split, P.T0 + 7 * P.DAY)
    X, y, rows, cols = P.build(split, T, evs, True)
    np.save(f"{P.DATA}/{pre_}Xva.npy", X); np.save(f"{P.DATA}/{pre_}yva.npy", y); np.save(f"{P.DATA}/{pre_}Rva.npy", rows)
    with open(f"{P.DATA}/{pre_}cols.txt", "w") as fh:
        fh.write("\n".join(cols))
    log(f"sanity val frame (ft vectors of c={P.FT_VALSWAP}) -> {P.DATA}/{pre_}Xva.npy {X.shape}")


# columns that do not read the fine-tuned vectors (must be identical between control and arm)
NONTASTE = ["i_imp", "i_clk", "i_ctr", "u_imp", "u_ctr", "h_len", "svd_uv", "svd_hq_cos", "svd_full_cos", "svd_roc",
            "svd_max_cos", "tr_sum5", "in_hist_cnt", "i_lc_all", "hrs_since_cut", "svd_full_cos_evmax"]

if __name__ == "__main__":
    if CMD == "fit":
        fit(float(ARGS[0]), int(ARGS[1]))
    elif CMD == "hookcheck":
        hookcheck(float(ARGS[0]), int(ARGS[1]) if len(ARGS) > 1 else 4000)
    elif CMD == "valframe":
        valframe()
    else:
        sys.exit("usage: mg_b1_oof_ft.py fit DAY FOLD | hookcheck DAYF [NEV] | valframe")
