"""Self-test and benchmark for phase2/sasrec/sasrec.py.

  python phase2/sasrec/test_sasrec.py --smoke                  # < 60 s, inline toy data; run FIRST on the venue GPU
  python phase2/sasrec/test_sasrec.py --data SYNTH_DIR         # benchmark on make_synth.py output (train.csv)
       [--split-day 5] [--end-day 7] [--epochs 20] [--seeds 0,1] [--no-exposure-ablation] [--oracle]

Benchmark protocol (leak-free time split inside train.csv): fit on rows with timestamp < T0 + split_day; test on
rows in [T0 + split_day, T0 + end_day). Test inputs are only each row's own history columns (clicks before the
event), as in Phase 2. Reports
  (a) next-click HR@10 / NDCG@10 over the full catalogue vs popularity and vs "most recent clicks" (+ pop fill);
  (b) global and mean within-slate AUC of score() on held-out shown slates (clicked vs not) vs popularity;
  (c) CPU/GPU train time and parameter count; user-bootstrap 95% CIs for the paired differences.
--oracle reads truth.npz for a reference ceiling (true generator probabilities); it is never used for fitting.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sasrec as S  # noqa: E402

DAY, T0 = 86400, 1737331200


# --------------------------------------------------------------------------------------------- held-out structures
def add_skips(df, users, ts, hist, vocab_enc, n_skip, seed=0, max_slates=60):
    """Typed histories for v2: append (item, t, 0) for up to n_skip random shown-not-clicked items of each of the
    user's slates in df strictly before ts (at most the last max_slates slates). Same sampling as
    build_sequences(skips=n_skip), with its own RNG."""
    import polars as pl
    if not n_skip:
        return hist
    rng = np.random.default_rng(seed + 7919)
    ev = (df.group_by("event_id", maintain_order=True)
            .agg(pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("item_id"), pl.col("clicked"))
            .sort(["user_id", "timestamp"]))
    by_u = {}
    for u, t, its, cl in zip(ev["user_id"].to_list(), ev["timestamp"].to_list(), ev["item_id"].to_list(),
                             ev["clicked"].to_list()):
        by_u.setdefault(u, []).append((t, its, cl))
    tcache = {}
    out = []
    for u, t, h in zip(users, ts, hist):
        sl = by_u.get(u, [])
        tl = tcache.setdefault(u, np.array([x[0] for x in sl], np.int64))
        j = int(np.searchsorted(tl, t, side="left"))
        extra = []
        for t_, its, cl in sl[max(0, j - max_slates):j]:
            neg = [i for i, c in zip(its, cl) if c == 0]
            if neg:
                pick = rng.choice(len(neg), min(n_skip, len(neg)), replace=False)
                extra += [(int(i), int(t_), 0) for i in vocab_enc([neg[k] for k in pick])]
        out.append(h + extra)
    return out


def heldout(df, lo, hi, vocab_enc, skips=0):
    """Rows with lo <= ts < hi -> per-slate (user, histories, cand, y) and per-click (histories, target).
    skips > 0: histories also carry shown-not-clicked entries (response 0) from the user's earlier slates in df."""
    import polars as pl
    d = df.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi))
    ev = (d.group_by("event_id", maintain_order=True)
           .agg(pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("item_id"), pl.col("clicked"),
                pl.col("history_item_ids").first(), pl.col("history_timestamps").first()))
    users = ev["user_id"].to_list()
    hist = []
    for hi_, ht_ in zip(ev["history_item_ids"].to_list(), ev["history_timestamps"].to_list()):
        it = vocab_enc(json.loads(hi_)); ts = json.loads(ht_)
        hist.append([(int(i), int(t), 1) for i, t in zip(it, ts)])
    K = int(ev["item_id"].list.len().max())
    cand = np.full((len(ev), K), -1, np.int64); y = np.zeros((len(ev), K), np.int8)
    for r, (its, cl) in enumerate(zip(ev["item_id"].to_list(), ev["clicked"].to_list())):
        cand[r, :len(its)] = vocab_enc(its); y[r, :len(cl)] = cl
    if skips:
        hist = add_skips(df, users, ev["timestamp"].to_list(), hist, vocab_enc, skips)
    return dict(users=np.array(users), hist=hist, cand=cand, y=y, ts=ev["timestamp"].to_list())


def auc(y, p):
    return S._auc(y, p)


def within_auc(Y, P):
    a = []
    for y, p in zip(Y, P):
        k = np.isfinite(p)
        y, p = y[k], p[k]
        if 0 < y.sum() < len(y):
            a.append(auc(y, p))
    return float(np.mean(a))


def topk_metrics(top, target):
    """top (n, k) ranked ids, target (n,) -> per-row hit and ndcg arrays."""
    hit_pos = np.argmax(top == target[:, None], 1)
    hit = (top == target[:, None]).any(1)
    ndcg = np.where(hit, 1.0 / np.log2(hit_pos + 2), 0.0)
    return hit.astype(float), ndcg


def boot_ci(groups, vals_a, vals_b, fn, n=300, seed=0):
    """User-bootstrap 95% CI of fn(b) - fn(a); vals are per-row arrays, groups the user of each row."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    rows_of = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    d = []
    for _ in range(n):
        pick = np.concatenate([rows_of[i] for i in rng.integers(0, len(ug), len(ug))])
        d.append(fn(vals_b, pick) - fn(vals_a, pick))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ------------------------------------------------------------------------------------------------------- benchmark
def benchmark(a):
    import polars as pl
    if not os.path.exists(os.path.join(a.data, "train.csv")):
        mk = os.path.join(HERE, "..", "..", "make_synth.py")
        subprocess.run([sys.executable, mk, "--out", a.data, "--users", "3000", "--items", "2000"], check=True)
    t = time.monotonic()
    df = pl.read_csv(os.path.join(a.data, "train.csv"), infer_schema_length=50_000)
    split, end = T0 + a.split_day * DAY, T0 + a.end_day * DAY
    print(f"loaded {len(df):,} rows ({time.monotonic() - t:.0f}s); fit < day {a.split_day}, test days "
          f"[{a.split_day}, {a.end_day})", flush=True)
    t = time.monotonic()
    seq = S.build_sequences(df, before=split, maxlen=a.maxlen)
    t_build = time.monotonic() - t
    lut = {v: i for i, v in enumerate(seq["vocab"])}
    enc = lambda ids: np.array([lut.get(str(x), -1) for x in ids], np.int64)
    H = heldout(df, split, end, enc)
    n_items = seq["n_items"]
    pop = seq["item_clicks"].astype(float)
    keep = H["cand"] >= 0
    # per-slate rows
    Yf = H["y"]
    has = Yf.sum(1) > 0
    # next-click rows = clicked test slates
    ci = np.flatnonzero(has)
    tgt = H["cand"][ci, Yf[ci].argmax(1)]
    hist_c = [H["hist"][i] for i in ci]
    print(f"test: {len(H['cand']):,} slates ({has.mean():.3f} with a click), {len(ci):,} next-click targets; "
          f"{(tgt < 0).sum()} targets unseen in training", flush=True)

    res = {}
    # ---- baselines
    pop_top = np.argsort(-pop, kind="stable")[:10]
    top_pop = np.tile(pop_top, (len(ci), 1))
    top_rec = np.empty((len(ci), 10), np.int64)
    for r, h in enumerate(hist_c):
        seen = []
        for it, _, _ in sorted(h, key=lambda x: -x[1]):
            if it >= 0 and it not in seen:
                seen.append(it)
        fill = [x for x in pop_top if x not in seen] + [x for x in np.argsort(-pop)[10:30] if x not in seen]
        top_rec[r] = (seen + fill)[:10]
    for name, top in (("pop", top_pop), ("recent+pop", top_rec)):
        res[name] = dict(zip(("hit", "ndcg"), topk_metrics(top, tgt)))
    P_pop = np.where(keep, pop[np.maximum(H["cand"], 0)], -np.inf)
    res["pop"]["P"] = P_pop
    inh = np.array([[c in {x[0] for x in h} for c in row] for h, row in zip(H["hist"], H["cand"])])
    res["recent+pop"]["P"] = np.where(keep, inh + pop[np.maximum(H["cand"], 0)] / (pop.max() + 1), -np.inf)
    if a.oracle:
        z = np.load(os.path.join(a.data, "truth.npz"))
        U, V, cu, prm = z["U"], z["V"], z["cu"], z["params"]
        uix = {u: i for i, u in enumerate(z["user_id"])}
        vix = np.array([list(z["item_id"]).index(v) for v in seq["vocab"]])
        uu = np.array([uix[u] for u in H["users"]])
        lastset = [set([x[0] for x in h][-20:]) for h in H["hist"]]
        rep = np.array([[c in s for c in row] for s, row in zip(lastset, H["cand"])])
        ut = prm[0] * np.einsum("nd,nkd->nk", U[uu], V[vix[np.maximum(H["cand"], 0)]]) + prm[1] * rep
        ut = np.where(keep, ut, -np.inf)
        m_ = np.maximum(ut.max(1), cu[uu])
        ez = np.exp(ut - m_[:, None])
        res["oracle"] = dict(P=ez / (ez.sum(1) + np.exp(cu[uu] - m_))[:, None])

    # ---- SASRec variants: "name:key=val,key=val;..." (keys: skips, loss, d, layers, maxlen, epochs, bs, lr)
    variants = []
    for spec in a.variants.split(";"):
        nm, _, kv = spec.partition(":")
        kw = dict(exposure=True)
        for x in filter(None, kv.split(",")):
            k_, v_ = x.split("=")
            kw[k_] = v_ if k_ == "loss" else (float(v_) if k_ == "lr" else int(v_))
        variants.append((nm, kw))
    if a.ablation:                      # one seed each: exposure off (next head only); plain SASRec (no mean-pool)
        variants += [("sasrec-noexpo", dict(exposure=False, seeds=a.seeds[:1])),
                     ("sasrec-nomeanpool", dict(exposure=True, mean_pool=False, seeds=a.seeds[:1]))]
    timings = {}
    seqs, helds = {(0, a.maxlen): seq}, {0: H}
    for vname, kw in variants:
        kw = dict(kw)
        sk, ml = kw.pop("skips", 0), kw.pop("maxlen", a.maxlen)
        if (sk, ml) not in seqs:
            seqs[(sk, ml)] = S.build_sequences(df, before=split, maxlen=ml, skips=sk, verbose=a.verbose)
        if sk not in helds:
            helds[sk] = dict(H, hist=add_skips(df, H["users"], H["ts"], H["hist"], enc, sk))
        sq, Hv = seqs[(sk, ml)], helds[sk]
        hist_cv = [Hv["hist"][i] for i in ci]
        fk = dict(epochs=a.epochs, d=a.d, bs=a.bs, lr=a.lr, layers=a.layers, loss=a.loss)
        fk.update({k_: kw.pop(k_) for k_ in list(kw) if k_ in fk})
        for sd in kw.pop("seeds", a.seeds):
            name = f"{vname}/s{sd}"
            t = time.monotonic()
            m = S.fit(sq, seed=sd, time_budget_s=a.budget, amp=a.amp, verbose=a.verbose, **fk, **kw)
            tt = time.monotonic() - t
            timings[name] = dict(train_s=round(tt, 1), epochs=len(m.history), device=str(S.device()),
                                 params=S.n_params(m), s_per_epoch=round(tt / max(len(m.history), 1), 2),
                                 skips=sk, maxlen=ml, **{k_: v_ for k_, v_ in fk.items() if k_ != "epochs"})
            top = S.candidates(m, hist_cv, 10, head="next")
            P = S.score(m, Hv["hist"], Hv["cand"])
            res[name] = dict(zip(("hit", "ndcg"), topk_metrics(top, tgt)))
            res[name]["P"] = P
            res[name]["Z"] = S.score(m, Hv["hist"], Hv["cand"], out="logit")
            if kw["exposure"]:
                topc = S.candidates(m, hist_cv, 10, head="choice")
                res[name + " (choice-head top10)"] = dict(zip(("hit", "ndcg"), topk_metrics(topc, tgt)))
            print(f"  {name}: {tt:.0f}s, {len(m.history)} epochs, {S.n_params(m):,} params", flush=True)
            if a.save:
                S.save(m, a.save.replace("{name}", vname).replace("{seed}", str(sd)))
    if a.dump:
        np.savez(a.dump, y=Yf, cand=H["cand"], users=H["users"], tgt=tgt, click_users=H["users"][ci],
                 **{f"P__{k}": v["P"] for k, v in res.items() if "P" in v},
                 **{f"Z__{k}": v["Z"] for k, v in res.items() if "Z" in v},
                 **{f"hit__{k}": v["hit"] for k, v in res.items() if "hit" in v},
                 **{f"ndcg__{k}": v["ndcg"] for k, v in res.items() if "ndcg" in v})

    # ---- report
    g_click = H["users"][ci]
    print("\n== next-click over the full catalogue (%d items), %d test clicks ==" % (n_items, len(ci)))
    print(f"{'model':34s} {'HR@10':>7s} {'NDCG@10':>8s}   dHR@10 vs pop [95% CI]   dHR@10 vs recent [95% CI]")
    mean_fn = lambda v, idx: v[idx].mean()
    for k, v in res.items():
        if "hit" not in v:
            continue
        extra = ""
        if k not in ("pop", "recent+pop"):
            c1 = boot_ci(g_click, res["pop"]["hit"], v["hit"], mean_fn)
            c2 = boot_ci(g_click, res["recent+pop"]["hit"], v["hit"], mean_fn)
            extra = (f"   {v['hit'].mean() - res['pop']['hit'].mean():+.4f} [{c1[0]:+.4f},{c1[1]:+.4f}]"
                     f"   {v['hit'].mean() - res['recent+pop']['hit'].mean():+.4f} [{c2[0]:+.4f},{c2[1]:+.4f}]")
        print(f"{k:34s} {v['hit'].mean():7.4f} {v['ndcg'].mean():8.4f}{extra}")
    print("\n== score() on held-out shown slates: %d slates, %d rows ==" % (len(keep), keep.sum()))
    print(f"{'model':34s} {'global AUC':>10s} {'within AUC':>10s}   dAUC vs pop [95% CI]")
    rows_u = np.repeat(H["users"], keep.sum(1))
    yk = Yf[keep]

    def g_auc(P_, idx):
        return auc(yk[idx], P_[idx])
    for k, v in res.items():
        if "P" not in v:
            continue
        Pk = v["P"][keep]
        extra = ""
        if k not in ("pop", "recent+pop", "oracle"):
            c = boot_ci(rows_u, res["pop"]["P"][keep], Pk, g_auc, n=a.boot)
            extra = f"   {auc(yk, Pk) - auc(yk, res['pop']['P'][keep]):+.4f} [{c[0]:+.4f},{c[1]:+.4f}]"
        print(f"{k:34s} {auc(yk, Pk):10.4f} {within_auc(Yf, v['P']):10.4f}{extra}")
    print("\n== timing ==")
    print(f"build_sequences {t_build:.1f}s")
    for k, v in timings.items():
        print(f"{k:34s} {v}")
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, device {S.device()}")


# ------------------------------------------------------------------------------------------------------------ smoke
def tiny_rows(n_users=300, n_items=150, n_ev=40, K=10, seed=0):
    """Toy Phase 1-format rows: 8-dim sphere tastes, MNL with no-click (like make_synth, much smaller)."""
    import polars as pl
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n_users, 8)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    V = rng.standard_normal((n_items, 8)); V /= np.linalg.norm(V, axis=1, keepdims=True)
    rows = []
    for u in range(n_users):
        ts = np.sort(rng.integers(T0, T0 + 7 * DAY, n_ev)) // 60 * 60
        ts = np.unique(ts)
        hist = []
        for e, t in enumerate(ts):
            sl = rng.choice(n_items, K, replace=False)
            z = np.r_[4.7 * V[sl] @ U[u], 2.5]
            p = np.exp(z - z.max()); p /= p.sum()
            ch = rng.choice(K + 1, p=p)
            h_i = json.dumps([int(x) for x, _ in hist[-20:]]); h_t = json.dumps([int(t_) for _, t_ in hist[-20:]])
            for k in range(K):
                rows.append((f"e{u}_{e}", u, int(sl[k]), int(t), h_i, h_t, int(ch == k)))
            if ch < K:
                hist.append((int(sl[ch]), int(t)))
    return pl.DataFrame(rows, schema=["event_id", "user_id", "item_id", "timestamp", "history_item_ids",
                                      "history_timestamps", "clicked"], orient="row")


def smoke(a):
    t0 = time.monotonic()
    print("device:", S.device(), "torch", torch.__version__, "CUDA", torch.version.cuda, flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    df = tiny_rows()
    split = T0 + 5 * DAY
    seq = S.build_sequences(df, before=split, maxlen=20)
    assert seq["vocab"] is None and seq["n_items"] <= 300
    lut = lambda ids: np.asarray(ids, np.int64)
    H = heldout(df, split, T0 + 7 * DAY, lut)
    for amp in ([None, "bf16"] if torch.cuda.is_available() else [None]):
        t = time.monotonic()
        m = S.fit(seq, epochs=a.smoke_epochs, amp=amp, verbose=False)
        P = S.score(m, H["hist"], H["cand"])
        keep = H["cand"] >= 0
        assert P.shape == H["cand"].shape and np.isfinite(P[keep]).all() and (P[keep] > 0).all() and (P[keep] < 1).all()
        a_m = auc(H["y"][keep], P[keep])
        a_p = auc(H["y"][keep], seq["item_clicks"][H["cand"][keep]] + 0.0)
        print(f"  amp={amp}: fit {time.monotonic() - t:.1f}s, held-out AUC {a_m:.4f} vs popularity {a_p:.4f}")
        assert a_m > a_p + 0.03, "SASRec did not learn the taste signal"
        print(f"PASS fit/score amp={amp}")
    # padding, empty histories, OOV, the 0-response entries
    cand = H["cand"][:4].copy(); cand[0, -3:] = -1; cand[1, 0] = 10 ** 6
    hist = [[], [(5, T0, 0)], H["hist"][2] + [(7, T0 + 6 * DAY, 0)], H["hist"][3]]
    P = S.score(m, hist, cand)
    assert np.isneginf(P[0, -3:]).all() and np.isfinite(P[1]).all() and np.isfinite(P[0, :-3]).all()
    assert np.allclose(S.score(m, [[]], cand[1:2]), S.score(m, [[(5, T0, 0)]], cand[1:2]), atol=1e-6), \
        "response-0 entries must not change the score"
    top = S.candidates(m, hist, 15)
    assert top.shape == (4, 15) and (top >= 0).all() and (top < seq["n_items"]).all()
    print("PASS padding / empty / OOV / candidates")
    with tempfile.TemporaryDirectory() as d:
        S.save(m, d + "/m.pt")
        m2 = S.load(d + "/m.pt")
        assert np.allclose(S.score(m2, H["hist"][:200], H["cand"][:200]), S.score(m, H["hist"][:200], H["cand"][:200]),
                           atol=1e-5)
        m3 = S.load(d + "/m.pt", dev=torch.device("cpu"))
        assert np.allclose(S.score(m3, H["hist"][:50], H["cand"][:50]), S.score(m, H["hist"][:50], H["cand"][:50]),
                           atol=1e-3)
    print("PASS save/load (incl. GPU -> CPU)")
    # v2: typed events (skip tokens) + full-catalogue CE + numpy export
    import sasrec_np as SN
    seq2 = S.build_sequences(df, before=split, maxlen=20, skips=1, verbose=False)
    m2 = S.fit(seq2, epochs=a.smoke_epochs, loss="full", verbose=False)
    assert m2.typed
    H2 = heldout(df, split, T0 + 7 * DAY, lut, skips=1)
    P2 = S.score(m2, H2["hist"], H2["cand"])
    assert np.isfinite(P2[keep]).all()
    a2 = auc(H2["y"][keep], P2[keep])
    print(f"  typed (skips=1) + full CE: held-out AUC {a2:.4f} vs popularity {a_p:.4f}")
    assert a2 > a_p + 0.03, "typed model did not learn"
    clicks_only = [[x for x in h if x[2] == 1] for h in H2["hist"][:100]]
    assert not np.allclose(S.score(m2, H2["hist"][:100], H2["cand"][:100]), S.score(m2, clicks_only, H2["cand"][:100])), \
        "typed model must use response-0 entries"
    with tempfile.TemporaryDirectory() as d:
        for mm, hh in ((m, hist), (m2, H2["hist"][:200])):
            cc = H2["cand"][:len(hh)].copy(); cc[0, -2:] = -1; cc[-1, 0] = 10 ** 6
            S.export_numpy(mm, d + "/m.npz")
            nm = SN.load(d + "/m.npz")
            za, zb = S.score(mm, hh, cc, out="logit"), SN.score(nm, hh, cc, out="logit")
            f = np.isfinite(za)
            assert (np.isfinite(zb) == f).all() and np.abs(za[f] - zb[f]).max() < 1e-4, np.abs(za[f] - zb[f]).max()
            assert (S.candidates(mm, hh, 10) == SN.candidates(nm, hh, 10)).mean() > 0.99
    print("PASS typed events / full CE / numpy export (max |logit diff| < 1e-4)")
    if not torch.cuda.is_available():
        print("SKIP bf16 (no CUDA here): run this smoke test on the venue GPU before using amp='bf16'")
    print(f"SMOKE OK ({time.monotonic() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-epochs", type=int, default=12)
    ap.add_argument("--data", default=os.path.join(tempfile.gettempdir(), "sasrec_synth"))
    ap.add_argument("--split-day", type=float, default=5)
    ap.add_argument("--end-day", type=float, default=7)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--maxlen", type=int, default=50)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--loss", default="sampled", choices=["sampled", "full"])
    ap.add_argument("--variants", default="sasrec:", help='e.g. "v1:;v2:skips=1,loss=full" (default: one v1 run)')
    ap.add_argument("--dump", default=None, help="npz with labels and every model's predictions (for toolkit/valid.py)")
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = torch default)")
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0])
    ap.add_argument("--budget", type=float, default=None, help="time budget per fit (s)")
    ap.add_argument("--amp", default=None, choices=[None, "bf16"])
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--no-exposure-ablation", dest="ablation", action="store_false")
    ap.add_argument("--oracle", action="store_true", help="also report true generator probabilities (truth.npz)")
    ap.add_argument("--save", default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    smoke(a) if a.smoke else benchmark(a)


if __name__ == "__main__":
    main()
