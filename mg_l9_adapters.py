#!/usr/bin/env python3
"""loop-magpie L9 ("L1x" column pack): mg_head.py adapters for L2 / L3 / L7 / L8 / L12 / L14 + the pack merge.

1. Adapters. mg_head.py imports this module when MG_ADAPTERS=mg_l9_adapters and calls register(H) with itself (this file
   never imports mg_head: it runs as __main__ and would re-execute). Each adapter is an H.ModuleAdapter subclass: the
   lineage script is imported with MODE=lib (defines data + functions, runs none of its modes), HCUT=1; final mode appends
   the eval events through H.append_eval and after_append() fixes the derived globals; columns(cut, evs) = that
   lineage's own per-cutoff fit at `cut` + its own frame/event_features columns for the 10 rows of each event in evs.
   Column names get the lineage prefix (l2_, l3_, l7_, l8_, l12_, l14_; L1 stays mg_head's l1_), so the pack never
   collides. The lineage config comes from env exactly as for the lineage's own job (mg_l9_driver.sh passes it).
     l2  mg_l2_mnl_box.py  : L1 fit -> MNL refinement (torch) -> l2_columns (COLS=l2: refined-factor + context columns)
     l3  mg_l3_clickals.py : click-only BM25 iALS fit -> event_features (dot0 / nfold dropped: HCUT=1 makes them copies)
     l7  mg_l7_bpmf.py     : Gibbs BPMF. L7_CACHE_DIR set (the L7 lineage job's data/mg_l7_cache) -> src=cache: P-bar /
                             Q-bar / variance traces from the lineage's chain cache at this cutoff (file
                             c<cut>_<TAG with _head|_final>_n*.npz; the chain's row stats were accumulated on the lineage's
                             own rows, so only the fit-level arrays are reused) -> "lite" columns (P-bar.Q-bar dot / cos /
                             norms / traces / an isotropic sd, context, slate-relative); a missing cache file -> own chain
                             at this cutoff, same lite columns (column set constant across days). L7_CACHE_DIR unset ->
                             src=chain: own chain on exactly the scored rows, L7's full frame (posterior row columns).
     l8  mg_l8_pairfac.py  : pairwise-difference factorisation -> event_features (dot0 / nfold dropped)
     l12 mg_l12_hpf.py     : HPF CAVI fit (reused from L12_CACHE_DIR = the L12 lineage job's data/mg_l12_cache when the
                             file c<cut>_<TAG with _head|_final>.npz exists: the fit does not depend on the scored rows)
                             -> frame (rate / sd / cos / context columns)
     l14 mg_l14_sph.py     : L1-sphere fit -> event_features (dot0 / nfold dropped); ev_clk recomputed from the current
                             r_click on every call (after the eval append and under LEAKTEST)
   Own caches (L7 chain / L12 fit) go to data/mg_l7_cache, data/mg_l12_cache with TAG ..._l9val / _l9final (never the
   lineage's names); off under SMOKE. LEAKTEST=1: every lineage cache and own cache is bypassed (both fits are real refits).
2. Pack merge (CLI, no mg_head import):
     PACK_MODE=val|final PACK_SRC="l1=<dir> l2=<dir> ..." PACK_OUT=<dir> [PACK_NAME=l9pack] [SMOKE=1] \
       python mg_l9_adapters.py pack
   per cutoff day: loads every lineage's mg_head_<lin>_<mode>_c<d>.npz, asserts identical row sets / cut / mode / day and
   constant per-lineage config across days, hstacks the columns (rows sorted), drops a column iff on EVERY day it is a
   byte-exact copy of an earlier column (the shared count / time columns: e_tb, e_dt, i_rimp, hlen, ...), writes
   PACK_OUT/mg_head_<PACK_NAME>_<mode>_c<d>.npz in mg_head's column-file format (lin = PACK_NAME), so
   `STEP=head LIN=<PACK_NAME> CD=<PACK_OUT> python mg_head.py` trains the pack head unchanged.
   `python mg_l9_adapters.py cachecheck`: lists the L7 / L12 lineage cache files the adapters would reuse (per mode and
   cutoff) and loads one of each (shape check). Imports the lineage modules (seconds), fits nothing.
Leak: each adapter is its lineage's own fit (slates with e_ts < cut, history with h_ts < cut) and its own columns for
scored events with e_ts >= cut (asserted by mg_head and by the lineage code); a reused cache is the same lineage fit at
the same cutoff and mode (pre-cutoff data only). The pack adds no data path: it only joins per-row columns of the same
cache rows. mg_head's LEAKTEST covers every adapter (refit with all labels / non-own slate items / history at or after
the cutoff randomised; caches bypassed).
"""
import glob
import hashlib
import os
import sys

import numpy as np

LMODE = {"val": "head", "final": "final"}      # mg_head HMODE -> the lineage script's MODE (in its cache TAG)
F32 = np.float32


def _leak():
    return int(os.environ.get("LEAKTEST", 0)) > 0


def register(H):
    """Called by mg_head.py (H = the running mg_head module): define the adapters and add them to H.ADAPTERS."""

    class Lin(H.ModuleAdapter):
        def __init__(self, final):
            super().__init__(final)
            self.tag0 = str(getattr(self.mod, "TAG", ""))          # TAG as imported (MODE=lib inside, if any)

        def after_append(self):
            M = self.mod
            M.ev_of_h = M.ev_of_h.astype(np.int64)                  # append_eval builds int32; L2 multiplies by NI
            M.hu = M.e_user[M.ev_of_h]
            if hasattr(M, "nE_all"):
                M.nE_all = len(M.e_user)

        def own_tag(self):
            return self.tag0.replace("_lib", f"_l9{H.HMODE}")

        def lineage_tag(self):
            return self.tag0.replace("_lib", "_" + LMODE[H.HMODE])

        def cfg(self):
            return self.tag0

    class L2(Lin):
        module, prefix = "mg_l2_mnl_box", "l2_"
        env = {"K": "16", "A": "0.3", "LAM": "3", "WS": "0.1", "INIT": "svd", "COLS": "l2"}

        def cfg(self):
            M = self.mod
            return (f"K{M.K}_A{M.A}_L{M.LAM}_W{M.WS}_{M.INIT}_SW{M.SW}_EP{M.EP}_lr{M.LR}_g{M.GAM}_hw{M.HW}_nn{M.NNEG}"
                    f"_rep{M.REP}_hd{M.HDEDUP}_{M.COLS}")

        def columns(self, cut, evs):
            M = self.mod
            F = M.fit(cut); R = M.refine(F, cut)
            assert F["cut"] == cut and R["cut"] == cut
            X, names, rows = M.columns(F, R, evs)
            del F, R
            return X, names, rows

    class L3(Lin):
        module, prefix, drop = "mg_l3_clickals", "l3_", {"dot0", "nfold"}
        env = {"K": "32", "ALPHA": "20", "LAM": "1", "BM25": "1", "SW": "15", "INIT": "rand"}

        def cfg(self):
            M = self.mod
            return f"{self.tag0}_SW{M.SW}_HCUT{M.HCUT}_sd{M.SEED}"

        def columns(self, cut, evs):
            M = self.mod
            F = M.fit(cut); assert F["cut"] == cut
            X, names, rows = M.event_features(F, evs)
            del F
            return X, names, rows

    class L8(Lin):
        module, prefix, drop = "mg_l8_pairfac", "l8_", {"dot0", "nfold"}
        env = {"K": "16", "LAM": "3", "WH": "0.5", "NOCLK": "0", "INIT": "l1", "SW": "25"}

        def cfg(self):
            M = self.mod
            return f"{self.tag0}_SW{M.SW}_HCUT{M.HCUT}_sd{M.SEED}"

        def columns(self, cut, evs):
            M = self.mod
            F = M.fit(cut); assert F["cut"] == cut
            X, names, rows = M.event_features(F, evs)
            del F
            return X, names, rows

    class L14(Lin):
        module, prefix, drop = "mg_l14_sph", "l14_", {"dot0", "nfold"}
        env = {"INIT": "svd", "K": "16", "SPH": "8", "SPH_MODE": "end", "W0": "0", "ANC": "0.3", "WSNC": "0.1",
               "WS": "0.1", "LAM": "3", "SW": "20"}

        def cfg(self):
            M = self.mod
            return f"{self.tag0}_SW{M.SW}_IVAR{M.IVAR}_B{M.BIAS}_SK{M.SKAGG}_HCUT{M.HCUT}_sd{M.SEED}"

        def columns(self, cut, evs):
            M = self.mod
            # the no-click flag of a skip row, from the CURRENT labels (after the eval append / under LEAKTEST); only
            # pre-cutoff events are ever looked up inside the fit
            M.ev_clk = np.bincount(M.r_ev, weights=M.r_click.astype(np.float64), minlength=len(M.e_user)) > 0
            F = M.fit(cut, evs); assert F["cut"] == cut
            X, names, rows = M.event_features(F, evs)
            del F
            return X, names, rows

    class L12(Lin):
        module, prefix = "mg_l12_hpf", "l12_"
        env = {"K": "24", "HA": "0.3", "HC": "0.3"}

        def cfg(self):
            return f"{self.tag0}_HCUT1"

        def columns(self, cut, evs):
            M = self.mod; R = None
            cdir = os.environ.get("L12_CACHE_DIR", "")
            if cdir and not _leak():
                p = f"{cdir}/c{cut}_{self.lineage_tag()}.npz"
                if os.path.exists(p):
                    R = dict(np.load(p))
                    assert R["gs"].shape == (M.NU, M.K) and R["ls"].shape == (M.NI, M.K), f"{p}: shapes"
                    H.log(f"L12 fit at {cut} reused from the lineage cache {p}")
                else:
                    H.log(f"L12 lineage cache {p} not found: fitting")
            if R is None:
                M.TAG = self.own_tag(); M.CACHE = 0 if (H.SMOKE or _leak()) else 1
                _, R = M.fit((cut, evs))
            X, names, rows = M.frame(cut, evs, {cut: R})
            del R
            return X, names, rows

    class L7(Lin):
        module, prefix = "mg_l7_bpmf", "l7_"
        env = {"K": "16", "SIG2": "0.25", "A": "0.3", "WS": "0.1", "LAM": "3", "INIT": "svd"}

        def src(self):
            return "cache" if os.environ.get("L7_CACHE_DIR") else "chain"

        def cfg(self):
            return f"{self.tag0}_src{self.src()}"

        def own_chain(self, cut, evs):
            M = self.mod
            M.TAG = self.own_tag(); M.CACHE = 0 if (H.SMOKE or _leak()) else 1
            c, R = M.chain((cut, evs))
            assert c == cut
            return R

        def columns(self, cut, evs):
            M = self.mod
            if self.src() == "chain":
                R = self.own_chain(cut, evs)
                return M.frame(cut, evs, {cut: R})
            R = None
            if not _leak():
                pat = f"{os.environ['L7_CACHE_DIR']}/c{cut}_{self.lineage_tag()}_n*.npz"
                fs = sorted(glob.glob(pat))
                if fs:
                    R = dict(np.load(fs[0])); H.log(f"L7 chain at {cut}: P-bar / Q-bar reused from {fs[0]}")
                else:
                    H.log(f"L7 lineage cache {pat} not found: running the chain here (lite columns)")
            if R is None:
                R = self.own_chain(cut, evs)
            return l7_lite(M, cut, evs, R, H.log)

    H.ADAPTERS.update({"l2": L2, "l3": L3, "l7": L7, "l8": L8, "l12": L12, "l14": L14})


def l7_lite(M, cut, evs, R, log):
    """L7 columns from the chain's fit-level arrays only (P-bar, Q-bar, per-user / per-item variance traces); the row
    accumulators (pm_dot, psd, pwin, ...) are not used. dsd = isotropic sd of p.q (traces spread evenly over K axes)."""
    rows = M.ev_rows[evs].ravel(); nE = len(evs); u = M.e_user[evs]; er = np.repeat(np.arange(nE), 10); it = M.r_item[rows]
    Pb, Qb = R["Pbar"].astype(np.float64), R["Qbar"].astype(np.float64)
    k = Pb.shape[1]
    assert Pb.shape == (M.NU, k) and Qb.shape == (M.NI, k) and R["pvtr"].shape == (M.NU,) and R["qvtr"].shape == (M.NI,)
    pnr = np.linalg.norm(Pb, axis=1); qnr = np.linalg.norm(Qb, axis=1)
    c = {}
    c["dotbar"] = (Pb[u][er] * Qb[it]).sum(1)
    c["cosbar"] = c["dotbar"] / ((pnr[u][er] + 1e-6) * (qnr[it] + 1e-6))
    c["pnorm"] = pnr[u][er]; c["qnorm"] = qnr[it]
    pv = R["pvtr"].astype(np.float64)[u][er]; qv = R["qvtr"].astype(np.float64)[it]
    c["pvtr"] = pv; c["qvtr"] = qv
    c["dsd"] = np.sqrt(np.maximum(pv * c["qnorm"] ** 2 / k + qv * c["pnorm"] ** 2 / k + pv * qv / k, 0))
    c["ducb"] = c["dotbar"] + c["dsd"]; c["dz"] = c["dotbar"] / (c["dsd"] + 1e-6)
    qn = (Qb / (qnr[:, None] + 1e-6)).astype(F32)
    c.update(M.ctx_cols(cut, evs, qn))
    M.add_rel(c, nE, ["dotbar", "cosbar", "ducb", "dz", "dsd", "hmean_cos", "hmax_cos", "last_cos", "i_ctr", "qnorm"],
              sm=("dotbar", "cosbar"))
    names = list(c)
    X = np.column_stack([np.asarray(c[n], dtype=F32) for n in names]); del c
    assert X.shape == (len(rows), len(names)) and len(set(names)) == len(names)
    bad = [n for j, n in enumerate(names) if not np.isfinite(X[:, j]).all()]
    assert not bad, f"non-finite columns {bad}"
    log(f"L7 lite frame cut {cut}: {nE} events, {X.shape[1]} cols")
    return X, names, rows


# ====================================================================== CLI: pack merge, cache check
def _load_sorted(path, lin, mode, day):
    z = np.load(path)
    assert str(z["lin"]) == lin and str(z["mode"]) == mode and int(z["day"]) == day, f"{path}: lin/mode/day"
    rows = z["rows"].astype(np.int64); o = np.argsort(rows, kind="stable")
    return rows[o], np.asarray(z["X"])[o], [str(x) for x in z["names"]], int(z["cut"]), str(z["cfg"]), int(z["smoke"])


def pack_main():
    mode = os.environ["PACK_MODE"]; assert mode in ("val", "final"), mode
    out = os.environ["PACK_OUT"]; name = os.environ.get("PACK_NAME", "l9pack"); smoke_env = int(os.environ.get("SMOKE", 0))
    srcs = [s.split("=", 1) for s in os.environ["PACK_SRC"].split()]
    assert srcs and all(len(s) == 2 for s in srcs), "PACK_SRC = 'lin=dir lin=dir ...'"
    days = list(range(1, 5 if mode == "val" else 8))
    path = lambda lin, dd, d: f"{dd}/mg_head_{lin}_{mode}_c{d}.npz"
    for lin, dd in srcs:
        for d in days:
            assert os.path.exists(path(lin, dd, d)), f"missing {path(lin, dd, d)}"
    # pass 1: names, configs, per-day byte hashes of every column
    names0, cfgs, dup_all, nrows = None, {}, None, {}
    for d in days:
        names, hashes, rows0, cut0 = [], [], None, None
        for lin, dd in srcs:
            rows, X, nm, cut, cf, sm = _load_sorted(path(lin, dd, d), lin, mode, d)
            assert smoke_env or not sm, f"{path(lin, dd, d)} is a SMOKE file"
            assert cfgs.setdefault(lin, cf) == cf, f"{lin}: config differs on day {d}"
            if rows0 is None:
                rows0, cut0 = rows, cut
            assert cut == cut0 and np.array_equal(rows, rows0), f"{lin} day {d}: rows / cutoff differ from {srcs[0][0]}"
            names += nm
            hashes += [hashlib.blake2b(np.ascontiguousarray(X[:, j]).tobytes(), digest_size=16).digest()
                       for j in range(X.shape[1])]
            del X
        assert len(set(names)) == len(names), f"duplicate column names across lineages: day {d}"
        if names0 is None:
            names0 = names
        assert names == names0, f"column names differ on day {d}"
        seen, dup = set(), np.zeros(len(names), bool)
        for j, h in enumerate(hashes):
            dup[j] = h in seen; seen.add(h)
        dup_all = dup if dup_all is None else (dup_all & dup)
        nrows[d] = len(rows0)
        print(f"pass 1 day {d}: {len(rows0):,} rows, {len(names)} columns, {int(dup.sum())} exact copies", flush=True)
    keep = np.flatnonzero(~dup_all)
    print(f"dropping {int(dup_all.sum())} columns that copy an earlier one on every day: "
          f"{[names0[j] for j in np.flatnonzero(dup_all)]}", flush=True)
    cfg = "|".join(f"{lin}:{cfgs[lin]}" for lin, _ in srcs)
    os.makedirs(out, exist_ok=True)
    for d in days:
        parts, rows0, cut0, smk = [], None, None, 0
        for lin, dd in srcs:
            rows, X, nm, cut, cf, sm = _load_sorted(path(lin, dd, d), lin, mode, d)
            rows0 = rows if rows0 is None else rows0; cut0 = cut; smk |= sm
            parts.append(X)
        Xp = np.hstack(parts)[:, keep].astype(F32); del parts
        nm = [names0[j] for j in keep]
        assert Xp.shape == (nrows[d], len(nm))
        p = f"{out}/mg_head_{name}_{mode}_c{d}.npz"
        np.savez(p + ".tmp.npz", rows=rows0, X=Xp, names=np.array(nm), cut=np.int64(cut0), mode=mode, day=d, lin=name,
                 cfg=cfg, smoke=smk)
        os.replace(p + ".tmp.npz", p)
        print(f"saved {p}: {Xp.shape[0]:,} rows x {Xp.shape[1]} columns, non-finite {int((~np.isfinite(Xp)).sum())}",
              flush=True)
        del Xp
    print(f"PACK_OK {name} {mode}: {len(keep)} columns from {[lin for lin, _ in srcs]}", flush=True)


def cachecheck_main():
    """Which lineage caches would the adapters reuse? (L7_CACHE_DIR / L12_CACHE_DIR, both modes, every cutoff.)"""
    import importlib
    T0, DAY = 1737331200, 86400
    os.environ["MODE"] = "lib"; os.environ["HCUT"] = "1"
    for lin, mod, var, env in (("l7", "mg_l7_bpmf", "L7_CACHE_DIR", {"K": "16", "SIG2": "0.25", "A": "0.3", "WS": "0.1",
                                                                     "LAM": "3", "INIT": "svd"}),
                               ("l12", "mg_l12_hpf", "L12_CACHE_DIR", {"K": "24", "HA": "0.3", "HC": "0.3"})):
        if lin not in os.environ.get("CC_LINS", "l7 l12").split():    # one lineage per process (its own config env)
            continue
        cdir = os.environ.get(var, "")
        if not cdir:
            print(f"{lin}: {var} unset: no reuse", flush=True); continue
        old = {k: os.environ.get(k) for k in env}
        for k, v in env.items():
            os.environ.setdefault(k, v)
        M = importlib.import_module(mod)
        for k, v in old.items():           # do not leak this lineage's defaults into the next one
            if v is None:
                os.environ.pop(k, None)
        tag0 = str(M.TAG); checked = False
        for hm, lm in LMODE.items():
            tag = tag0.replace("_lib", "_" + lm)
            for d in range(1, 5 if hm == "val" else 8):
                cut = T0 + d * DAY
                pat = f"{cdir}/c{cut}_{tag}" + ("_n*.npz" if lin == "l7" else ".npz")
                fs = sorted(glob.glob(pat))
                print(f"{lin} {hm} day {d}: {'FOUND ' + fs[0] if fs else 'missing ' + pat}", flush=True)
                if fs and not checked:
                    z = np.load(fs[0])
                    if lin == "l7":
                        assert z["Pbar"].shape[0] == M.NU and z["Qbar"].shape[0] == M.NI and "pvtr" in z and "qvtr" in z
                    else:
                        assert z["gs"].shape == (M.NU, M.K) and z["ls"].shape == (M.NI, M.K)
                    checked = True; print(f"  {fs[0]}: arrays OK", flush=True)
        del sys.modules[mod]
    print("CACHECHECK_DONE", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "pack":
        pack_main()
    elif cmd == "cachecheck":
        cachecheck_main()
    else:
        raise SystemExit("usage: python mg_l9_adapters.py pack|cachecheck (adapters: MG_ADAPTERS=mg_l9_adapters mg_head.py)")
