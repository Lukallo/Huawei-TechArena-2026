#!/usr/bin/env python3
"""Item exposure process and look-ahead exposure counts (docs/PROBE_TRANSFORMER.md section 16).

Question: how does the generator choose which 10 items to show, and do item exposure counts (label-free, so they may
look past the event and into the eval file) predict the click beyond our LightGBM? Slates as taste evidence are closed
(docs/SLATE_EVIDENCE.md); this is only about exposure dynamics and popularity.

Stage `describe` (real train + eval, no labels except where stated):
  impression-count distribution; day-to-day stability, hourly over-dispersion, entry/exit of items; exposure response
  to a click (item shown to other users, and to the same user, after a click vs after a skip of the same item);
  dependence on time bucket, day_type and row slot; co-showing of item pairs vs independent draws.
Stage `test` (VAL_DAY=4 cache, data/ovn_*):
  per candidate, impressions of the item in the 1h/6h/24h before and after the event, over the whole validation
  window [c, T0+7d) (the analogue of eval-file counts), trend, age since first impression, rank inside the slate.
  Increment over LightGBM two ways, both 2-fold cross-fitted by user (one val event per user) with a paired bootstrap
  over users: (a) conditional logit a*logit(p_lgb) + w.z on clicked events (within-event AUC, as appeal_test.py);
  (b) LightGBM residual boosting from init_score = logit(p_lgb) on the 141 pipeline features with and without the
  group (global and within-event AUC; the without-group run is the control, so refitting gains cancel).

  python exposure_test.py describe
  python exposure_test.py test            (optional 3rd arg: only groups whose name contains it, e.g. tilt)
"""
import sys

import numpy as np

T0, DAY, H = 1737331200, 86400, 3600
CUT = T0 + 7 * DAY
rng = np.random.default_rng(0)


def load_rows():
    z = np.load("data/train.npz"); e = np.load("data/eval.npz")
    tr = dict(item=z["r_item"], ev=z["r_ev"], user=z["r_user"], click=z["r_click"],
              ts=z["e_ts"], tb=z["e_tb"], dt=z["e_dt"], eu=z["e_user"])
    ev = dict(item=e["r_item"], ev=e["r_ev"], ts=e["e_ts"], user=e["r_user"])
    return tr, ev


def describe():
    tr, ev = load_rows()
    o = np.argsort(tr["ev"], kind="stable").reshape(-1, 10)
    assert (np.diff(tr["ev"][o[:, 0]]) > 0).all()
    I = tr["item"][o]; C = tr["click"][o]; ts = tr["ts"][tr["ev"][o[:, 0]]]
    tb = tr["tb"][tr["ev"][o[:, 0]]]; dt = tr["dt"][tr["ev"][o[:, 0]]]; U = tr["eu"][tr["ev"][o[:, 0]]]
    nE = len(I); nI = int(max(I.max(), ev["item"].max())) + 1
    print(f"train events {nE:,}, items seen {len(np.unique(I)):,}, eval items {len(np.unique(ev['item'])):,}")
    print(f"distinct items per slate: {np.mean([len(set(r)) for r in I[:20000]]):.3f} (first 20k events)")

    # 1. impression-count distribution
    imp = np.bincount(I.ravel(), minlength=nI); s = np.sort(imp[imp > 0])[::-1]
    q = np.percentile(s, [10, 25, 50, 75, 90, 99, 99.9])
    print("\n[1] impressions per item (train, items with >=1):", dict(zip([10, 25, 50, 75, 90, 99, 99.9], q.astype(int))),
          f"max {s[0]:,}, mean {s.mean():.1f}, var/mean {s.var() / s.mean():.1f}")
    for f in (0.01, 0.1):
        print(f"    top {f:.0%} of items carry {s[:int(len(s) * f)].sum() / s.sum():.1%} of impressions")
    clk = np.bincount(I.ravel(), weights=C.ravel(), minlength=nI)
    m = imp >= 50
    print(f"    corr(log imp, ctr) over items with >=50 imp: {np.corrcoef(np.log(imp[m]), clk[m] / imp[m])[0, 1]:+.3f};"
          f" corr(log imp, log clicks+1): {np.corrcoef(np.log(imp[m]), np.log1p(clk[m]))[0, 1]:+.3f}")

    # 2. time dynamics: per-day counts per item
    d = ((ts - T0) // DAY).clip(0, 6)
    D = np.zeros((7, nI), np.int32)
    for k in range(7):
        D[k] = np.bincount(I[d == k].ravel(), minlength=nI)
    De = np.bincount(ev["item"], minlength=nI)
    top = imp >= 70
    lD = np.log1p(D[:, top].astype(float))
    print("\n[2] corr of log(1+daily imp) across items (imp>=70), day k vs k+1:",
          [round(np.corrcoef(lD[k], lD[k + 1])[0, 1], 3) for k in range(6)],
          f" day0 vs day6: {np.corrcoef(lD[0], lD[6])[0, 1]:.3f}")
    print(f"    corr(log1p train-week imp, log1p eval-week imp), all items seen: "
          f"{np.corrcoef(np.log1p(imp[(imp + De) > 0]), np.log1p(De[(imp + De) > 0]))[0, 1]:.3f}")
    tot = D.sum(0)
    # expected per-day share under a constant rate is proportional to day volume
    vol = D.sum(1) / D.sum()
    mm = tot >= 70
    chi = (((D[:, mm] - tot[mm] * vol[:, None]) ** 2) / (tot[mm] * vol[:, None])).sum(0)
    print(f"    day-to-day dispersion, items with >=70 train imp ({mm.sum():,}): mean chi2(6df) {chi.mean():.1f} "
          f"(Poisson constant rate: 6), share > 22.5 (p<.001): {(chi > 22.5).mean():.1%}")
    first = np.argmax(D > 0, 0); last = 6 - np.argmax(D[::-1] > 0, 0)
    seen = tot > 0
    print(f"    items first seen on day k (of those seen): {np.bincount(first[seen], minlength=7)}")
    print(f"    items last seen on day k: {np.bincount(last[seen], minlength=7)}")
    print(f"    eval items never shown in train: {((De > 0) & ~seen).sum():,} of {(De > 0).sum():,}; "
          f"their eval impressions {De[~seen].sum() / De.sum():.2%}")
    # hourly over-dispersion within a day, items with >=20 imp on day 2
    hr = ((ts - T0) // H).astype(np.int64)
    sel = d == 2; Hh = hr[sel] - 48; Ii = I[sel]
    k2 = D[2] >= 20
    cnt = np.zeros((k2.sum(), 24)); idx = -np.ones(nI, np.int64); idx[k2] = np.arange(k2.sum())
    rr = np.repeat(Hh, 10); ii = idx[Ii.ravel()]; g = ii >= 0
    np.add.at(cnt, (ii[g], rr[g]), 1)
    hv = np.bincount(Hh, minlength=24) * 10.0; hv /= hv.sum()
    exp_ = cnt.sum(1, keepdims=True) * hv
    chi_h = ((cnt - exp_) ** 2 / np.maximum(exp_, 1e-9)).sum(1)
    print(f"    hourly dispersion on day 2, items with >=20 imp ({k2.sum():,}): mean chi2(23df) {chi_h.mean():.1f} "
          f"(Poisson: 23), share > 49.7 (p<.001): {(chi_h > 49.7).mean():.1%}")

    # 3. exposure response to clicks. Other users only: impressions of item i to users other than u in (t, t+w]
    # vs [t-w, t), for a clicked vs a skipped impression. Constant rates predict after = before for both.
    z = np.load("data/train.npz"); hoff = z["h_off"]; hit = z["h_item"]; E = tr["ev"][o[:, 0]]
    hev = np.repeat(np.arange(len(hoff) - 1), np.diff(hoff))
    inh = np.isin(E[:, None].astype(np.int64) * nI + I, hev.astype(np.int64) * nI + hit)
    del hev
    print(f"\n[3] candidates in the user's last-20 history {inh.mean():.4f}; in-history candidates per slate "
          f"{np.round(np.bincount(inh.sum(1))[:4] / nE, 4)} (Binomial(10, {inh.mean():.4f}): "
          f"{np.round([(1 - inh.mean()) ** 10, 10 * inh.mean() * (1 - inh.mean()) ** 9, 45 * inh.mean() ** 2 * (1 - inh.mean()) ** 8], 4)})")
    hl = np.diff(hoff)[E]
    print("    in-history candidates per slate by history length [1,5) [5,10) [10,20) 20:",
          [round(float(inh[(hl >= a_) & (hl < b_)].sum(1).mean()), 3) for a_, b_ in ((1, 5), (5, 10), (10, 20), (20, 21))])
    nU = int(U.max()) + 1
    fI = I.ravel(); fT = np.repeat(ts, 10); fU = np.repeat(U, 10).astype(np.int64); fC = C.ravel(); fH = inh.ravel()
    ka = np.sort(fI.astype(np.int64) * (1 << 21) + (fT - T0))
    ku = np.sort((fI.astype(np.int64) * nU + fU) * (1 << 21) + (fT - T0))
    sub = rng.choice(len(fI), 1_500_000, replace=False); sub = sub[(fT[sub] > T0 + DAY) & (fT[sub] < T0 + 6 * DAY)]
    qa = fI[sub].astype(np.int64) * (1 << 21) + (fT[sub] - T0)
    qu = (fI[sub].astype(np.int64) * nU + fU[sub]) * (1 << 21) + (fT[sub] - T0)
    cnt = lambda k, q, w0, w1: np.searchsorted(k, q + w1, "right") - np.searchsorted(k, q + w0, "left")
    c1 = fC[sub] == 1
    print("    exposure to OTHER users around an impression (days 1-6, 1.07M sampled impressions); "
          "diff = mean log((after+1)/(before+1)), clicked minus skipped, 95% bootstrap CI:")
    for w in (H, 6 * H, DAY, 2 * DAY):
        aft = cnt(ka, qa, 1, w) - cnt(ku, qu, 1, w); bef = cnt(ka, qa, -w, -1) - cnt(ku, qu, -w, -1)
        r = np.log((aft + 1) / (bef + 1)); r1, r0 = r[c1], r[~c1]
        bs = [r1[rng.integers(0, len(r1), len(r1))].mean() - r0[rng.integers(0, len(r0), len(r0))].mean() for _ in range(200)]
        print(f"    w={w // H:2d}h clicked: before {bef[c1].mean():6.2f} after {aft[c1].mean():6.2f} | skipped: before "
              f"{bef[~c1].mean():6.2f} after {aft[~c1].mean():6.2f} | diff {r1.mean() - r0.mean():+.4f} "
              f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
        su = cnt(ku, qu, 1, w); sb = cnt(ku, qu, -w, -1)
        print("          same user, shown again after / before: " + "; ".join(
            f"{nm} {su[m].mean():.4f} / {sb[m].mean():.4f}" for nm, m in
            (("clicked", c1), ("skipped in-history", ~c1 & fH[sub]), ("skipped not in history", ~c1 & ~fH[sub]))))
    del ka, ku
    # same user: is item i in the user's next slate, clicked vs skipped
    eo = np.lexsort((ts, U)); Us = U[eo]; nxt = np.full(nE, -1); same = Us[1:] == Us[:-1]
    nxt[eo[:-1][same]] = eo[1:][same]
    has = nxt >= 0
    a = I[has]; b = I[nxt[has]]; cc = C[has]
    inn = (a[:, :, None] == b[:, None, :]).any(2)
    print(f"    same user, item in user's NEXT slate: after click {inn[cc == 1].mean():.4f}, after skip {inn[cc == 0].mean():.4f}"
          f" (events with a next event {has.mean():.1%})")
    # chance level: item in a random other user's slate at similar time
    perm = rng.permutation(np.nonzero(has)[0]); b2 = I[nxt[perm]]
    print(f"    chance (item in a random user's next slate): {(a[:, :, None] == b2[:, None, :]).any(2).mean():.4f}")
    # gap to next event after click vs no click
    gap = (ts[nxt[has]] - ts[has]) / H; anyc = cc.max(1) == 1
    print(f"    median gap to next event (h): after click event {np.median(gap[anyc]):.2f}, after no-click {np.median(gap[~anyc]):.2f}")

    # 4. time bucket, day type, slot
    print("\n[4] slot: click rate by slot", np.round(C.mean(0), 4))
    pr = np.log1p(imp)[I]
    print("    mean log1p(item train imp) by slot", np.round(pr.mean(0), 4))
    print(f"    tb values {np.unique(tb)}, dt values {np.unique(dt)}")
    for name, v in (("tb", tb), ("dt", dt)):
        # per-category item mix: chi2 of category x item for items with >=200 imp, vs permuted labels
        big = imp >= 200; idx = -np.ones(nI, np.int64); idx[big] = np.arange(big.sum())
        cats = np.unique(v)
        def chi_of(vv):
            M = np.zeros((len(cats), big.sum()))
            for j, cv in enumerate(cats):
                ii = idx[I[vv == cv].ravel()]; M[j] = np.bincount(ii[ii >= 0], minlength=big.sum())
            E = M.sum(1, keepdims=True) * M.sum(0, keepdims=True) / M.sum()
            return ((M - E) ** 2 / E).sum() / ((len(cats) - 1) * (big.sum() - 1))
        print(f"    item mix by {name}: chi2/df {chi_of(v):.3f}, with {name} permuted across events {chi_of(rng.permutation(v)):.3f}"
              f" (1.0 = independent); click rate by {name}: " +
              ", ".join(f"{cv}:{C[v == cv].max(1).mean():.3f}" for cv in cats))
    # does slate popularity depend on day/hour (tb)?
    print("    mean log1p(item imp) of slate by tb:", {int(c_): round(float(pr[tb == c_].mean()), 4) for c_ in np.unique(tb)})

    # 5. co-showing: pairs in the same slate vs product of marginals (items with >=300 imp)
    big = imp >= 300; idx = -np.ones(nI, np.int64); idx[big] = np.arange(big.sum()); nb = int(big.sum())
    for label, J in (("all candidates", idx[I]), ("history re-shows removed", np.where(inh, -1, idx[I]))):
        copairs(label, J, nb, nE)
    ov = (a[:, :, None] == b[:, None, :]).any(2).sum(1); ov2 = (a[:, :, None] == b2[:, None, :]).any(2).sum(1)
    print(f"    consecutive slates of the same user share {ov.mean():.3f} items (random pairing {ov2.mean():.3f})")

    # 6. null: the same slates redrawn as 10 independent draws without replacement, prob proportional to the item's
    # train impressions. Co-showing ratio and per-user popularity tilt, real vs null.
    w = imp / imp.sum(); S = np.empty((nE, 10), np.int64)
    for k in range(0, nE, 50000):
        n = min(50000, nE - k); S[k:k + n] = [rng.choice(nI, 10, replace=False, p=w) for _ in range(n)]
    copairs("NULL independent draws", idx[S], nb, nE)
    li = np.log(np.maximum(imp, 1)); rs = np.nanmean(np.where(inh, np.nan, li[I]), 1); ss = li[S].mean(1)
    print(f"\n[6] slate mean log-imp (non-history slots): real sd {np.nanstd(rs):.4f}, null sd {ss.std():.4f}")
    eo = np.lexsort((ts, U)); same = U[eo][1:] == U[eo][:-1]; p0, p1 = eo[:-1][same], eo[1:][same]
    print(f"    corr(slate mean, same user's next slate mean): real {np.corrcoef(rs[p0], rs[p1])[0, 1]:+.4f}, "
          f"null {np.corrcoef(ss[p0], ss[p1])[0, 1]:+.4f}")
    hm = np.array([li[hit[hoff[e_]:hoff[e_ + 1]]].mean() if hoff[e_ + 1] > hoff[e_] else np.nan for e_ in E[:200000]])
    g = ~np.isnan(hm)
    print(f"    corr(slate mean, mean log-imp of the user's history clicks), first 200k events: real "
          f"{np.corrcoef(rs[:200000][g], hm[g])[0, 1]:+.4f}, null {np.corrcoef(ss[:200000][g], hm[g])[0, 1]:+.4f}")
    anyc = C.max(1) == 1; qs = np.nanpercentile(rs, [20, 40, 60, 80]); qb = np.digitize(rs, qs)
    print("    click-event rate by slate-mean quintile:", [round(float(anyc[qb == k].mean()), 4) for k in range(5)])


def copairs(label, J, nb, nE):
    pairs = []
    for x in range(10):
        for y in range(x + 1, 10):
            g = (J[:, x] >= 0) & (J[:, y] >= 0)
            lo = np.minimum(J[g, x], J[g, y]); hi = np.maximum(J[g, x], J[g, y])
            pairs.append(lo * nb + hi)
    pk, pc = np.unique(np.concatenate(pairs), return_counts=True)
    pi = np.bincount(J[J >= 0], minlength=nb) / nE   # per-event inclusion prob approx
    lo = pk // nb; hi = pk % nb
    expct = nE * pi[lo] * pi[hi]
    n_pairs_total = nb * (nb - 1) // 2; expected_total = nE * ((pi.sum() ** 2 - (pi ** 2).sum()) / 2)
    print(f"\n[5] co-showing ({label}) among {nb:,} items with >=300 imp: observed pair-slots {pc.sum():,}, expected under independence "
          f"{expected_total:,.0f} (ratio {pc.sum() / expected_total:.4f}); distinct pairs seen {len(pk):,} of {n_pairs_total:,}")
    from scipy.stats import poisson
    pv = poisson.sf(pc - 1, expct)
    print(f"    pairs with Poisson p < 1e-6 (would be ~{n_pairs_total * 1e-6:.1f} by chance): {(pv < 1e-6).sum():,}")


C_VAL = T0 + 4 * DAY


def exposure_features():
    """Label-free item exposure features for the VAL_DAY=4 rows. The row's own impression is excluded everywhere."""
    z = np.load("data/train.npz"); e = np.load("data/eval.npz")
    R = np.load("data/ovn_Rva.npy"); r_ev = z["r_ev"]; e_ts = z["e_ts"]; r_item = z["r_item"]
    it = r_item[R].astype(np.int64); t = e_ts[r_ev[R]] - T0
    trt = e_ts[r_ev] - T0; evt = e["e_ts"][e["r_ev"]] - T0
    key = lambda i, s: i.astype(np.int64) * (1 << 21) + s
    k_tr = np.sort(key(r_item, trt)); k_all = np.sort(np.r_[k_tr, key(e["r_item"], evt)])
    k_tg = np.sort(key(it, t))                            # the validation targets only: the eval-file analogue
    q = key(it, t)
    cnt = lambda k, w0, w1: (np.searchsorted(k, q + w1, "right") - np.searchsorted(k, q + w0, "left")).astype(np.float64)
    F = {}
    for w in (1, 6, 24):
        F[f"b{w}h"] = cnt(k_tr, -w * H, -1)               # before, all users
        F[f"a{w}h"] = cnt(k_tr, 1, w * H)                 # after, all users (more than eval would have)
        F[f"a{w}h_tg"] = cnt(k_tg, 1, w * H)              # after, other validation targets only (as in the eval file)
    c0, c1 = C_VAL - T0, 7 * DAY
    F["win"] = (np.searchsorted(k_tr, key(it, c1), "left") - np.searchsorted(k_tr, key(it, c0), "left")) - 1.0
    F["tgt"] = np.bincount(it, minlength=50000)[it] - 1.0
    F["tot_all"] = (np.searchsorted(k_all, key(it, 14 * DAY), "left") - np.searchsorted(k_all, key(it, -1), "right")) - 1.0
    F["prev72"] = cnt(k_tr, -96 * H, -24 * H - 1)
    F["trend"] = np.log((F["b24h"] + 1) / (F["prev72"] / 3 + 1))
    first = np.full(50000, np.iinfo(np.int64).max); np.minimum.at(first, r_item, trt)
    F["age_h"] = (t - first[it]) / H
    for c in ("tgt", "win", "b24h", "tot_all"):
        v = F[c].reshape(-1, 10)
        F[f"{c}_rk"] = ((v[:, :, None] > v[:, None, :]).sum(2) + 0.5 * ((v[:, :, None] == v[:, None, :]).sum(2) - 1)).ravel() / 9
    W = F["win"].reshape(-1, 10); F["win_share"] = (W / (W.sum(1, keepdims=True) + 1e-9)).ravel()
    # user popularity tilt of slates: mean log exposure rate of the items in the user's EARLIER slates (all before the
    # target, so label-free and the same as what an eval user's train slates give) and of the current slate
    li = np.log1p(np.bincount(np.r_[r_item, e["r_item"]], minlength=50000).astype(np.float64))
    eu = z["e_user"]; ev_li = np.bincount(r_ev, weights=li[r_item], minlength=len(eu)) / 10
    tu = eu[r_ev[R[::10]]]; tt = t[::10] + T0
    tmin = np.full(eu.max() + 1, -1); tmin[tu] = tt
    early = (tmin[eu] > 0) & (e_ts < tmin[eu])
    s_ = np.bincount(eu[early], weights=ev_li[early], minlength=eu.max() + 1); n_ = np.bincount(eu[early], minlength=eu.max() + 1)
    u_sl = np.where(n_[tu] > 0, s_[tu] / np.maximum(n_[tu], 1), np.nan); u_sl = np.where(np.isnan(u_sl), np.nanmean(u_sl), u_sl)
    lic = li[it]; s_mean = lic.reshape(-1, 10).mean(1)
    F["s_mean"] = np.repeat(s_mean, 10); F["u_sl"] = np.repeat(u_sl, 10); F["u_nsl"] = np.repeat(n_[tu], 10).astype(np.float64)
    F["d_s"] = lic - F["s_mean"]; F["d_u"] = lic - F["u_sl"]; F["x_u"] = lic * (F["u_sl"] - u_sl.mean())
    return F


GROUPS = {
    "before 1/6/24h": ["b1h", "b6h", "b24h"],
    "after 1/6/24h, all users": ["a1h", "a6h", "a24h"],
    "after 1/6/24h, targets only": ["a1h_tg", "a6h_tg", "a24h_tg"],
    "window counts (eval-file analogue)": ["win", "tgt", "tot_all"],
    "trend + age": ["trend", "age_h"],
    "slate rank / share": ["tgt_rk", "win_rk", "b24h_rk", "tot_all_rk", "win_share"],
}
GROUPS["all exposure features"] = [c for g in list(GROUPS.values()) for c in g]
GROUPS["user slate popularity tilt"] = ["s_mean", "u_sl", "u_nsl", "d_s", "d_u", "x_u"]
COUNTS = {"u_nsl", "b1h", "b6h", "b24h", "a1h", "a6h", "a24h", "a1h_tg", "a6h_tg", "a24h_tg", "win", "tgt", "tot_all", "prev72"}


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def within_ev(S, Y):
    sc = (S * Y).sum(1)[:, None]
    return ((sc > S) + 0.5 * (sc == S)).sum(1) / 9 - 1 / 18                 # per-event within AUC (clicked events)


def clogit_fit(F, Y):
    from scipy.optimize import minimize

    def nll(th):
        u = F @ th; u -= u.max(1, keepdims=True); p = np.exp(u); p /= p.sum(1, keepdims=True)
        return -(np.log((p * Y).sum(1) + 1e-30)).sum(), -np.einsum("nk,nkf->f", Y - p, F)
    return minimize(nll, np.r_[1.0, np.zeros(F.shape[2] - 1)], jac=True, method="L-BFGS-B").x


def wauc(order, y, w):
    """Weighted global AUC from a precomputed ascending score order (ties ignored; the scores are continuous)."""
    yo = y[order]; wo = w[order]; wn = wo * (1 - yo); pos = wo * yo
    neg_below = np.cumsum(wn) - wn
    return float((pos * neg_below).sum() / (pos.sum() * wn.sum()))


def test():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    cols = open("data/ovn_cols.txt").read().split()
    X = np.load("data/ovn_Xva.npy", mmap_mode="r"); y = np.load("data/ovn_yva.npy").astype(np.float64)
    p = np.load("data/ovn_pva_lgb.npy").astype(np.float64); base = logit(p)
    nE = len(y) // 10; Y = y.reshape(-1, 10); has = Y.max(1) == 1; Yh = Y[has]
    F = exposure_features()
    Z = {}
    for c, v in F.items():
        v = np.log1p(np.maximum(v, 0)) if c in COUNTS or c == "age_h" else v
        Z[c] = (v - v.mean()) / (v.std() + 1e-9)
    print(f"VAL_DAY=4: {nE:,} events (one per user), {has.sum():,} clicked; LightGBM global {roc_auc_score(y, p):.5f}, "
          f"within {within_ev(base.reshape(-1, 10)[has], Yh).mean():.5f}")
    print("\nfeature alone: global AUC, within-event AUC (clicked events), mean raw value")
    ip = np.asarray(X[:, cols.index("i_imp")], dtype=np.float64)
    for c, v in list(F.items()) + [("i_imp (cache)", ip)]:
        print(f"  {c:16s} {roc_auc_score(y, v):.4f}  {within_ev(v.reshape(-1, 10)[has], Yh).mean():.4f}   {v.mean():9.2f}")
    for c in ("tgt", "win", "tot_all", "b24h"):
        print(f"  corr(log1p {c}, log1p i_imp) {np.corrcoef(np.log1p(F[c]), np.log1p(ip))[0, 1]:.3f}")
    hp = np.asarray(X[::10, cols.index("h_pop_mean")], dtype=np.float64)
    print(f"  corr(u_sl, h_pop_mean) {np.corrcoef(F['u_sl'][::10], hp)[0, 1]:.3f}; corr(s_mean, h_pop_mean) "
          f"{np.corrcoef(F['s_mean'][::10], hp)[0, 1]:.3f}; corr(s_mean, u_sl) {np.corrcoef(F['s_mean'][::10], F['u_sl'][::10])[0, 1]:.3f}")
    groups = {g: cs for g, cs in GROUPS.items() if len(sys.argv) < 3 or sys.argv[2] in g}

    fold = rng.random(nE) < 0.5                                            # by event = by user (one event per user)
    B = [rng.integers(0, nE, nE) for _ in range(300)]
    Bw = [np.repeat(np.bincount(b, minlength=nE).astype(np.float64), 10) for b in B]
    pos_in_has = -np.ones(nE, np.int64); pos_in_has[has] = np.arange(has.sum())
    Bh_idx = [pos_in_has[b][pos_in_has[b] >= 0] for b in B]

    def ci(d_ev):
        """Paired bootstrap over users of a per-clicked-event difference."""
        v = [d_ev[b].mean() for b in Bh_idx]
        return d_ev.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5)

    print("\n(a) conditional logit a*logit(p_lgb) + w.z on clicked events, 2-fold by user: within-event AUC gain")
    Bh = base.reshape(-1, 10)[has]; fh = fold[has]; r0 = within_ev(Bh, Yh)
    for g, cs in groups.items():
        Fz = np.stack([Bh] + [Z[c].reshape(-1, 10)[has] for c in cs], 2); S = np.zeros_like(Bh); ws = []
        for f in (True, False):
            th = clogit_fit(Fz[fh == f], Yh[fh == f]); S[fh != f] = Fz[fh != f] @ th; ws.append(th[1:] / th[0])
        m, lo, hi = ci(within_ev(S, Yh) - r0)
        print(f"  + {g:36s} gain {m:+.5f} [{lo:+.5f}, {hi:+.5f}]   weights/base {np.round(np.mean(ws, 0), 3)}")

    print("\n(b) LightGBM residual from init_score = logit(p_lgb), 141 pipeline features +/- group, 2-fold by user")
    rf = np.repeat(fold, 10)
    prm = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=400, feature_fraction=0.7,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, num_threads=8, verbose=-1, seed=0)
    X0 = np.asarray(X, dtype=np.float32)

    def run(cs):
        M = X0 if not cs else np.hstack([X0, np.stack([F[c] for c in cs], 1).astype(np.float32)])
        out = np.zeros(len(y))
        for f in (True, False):
            tr_, te_ = rf == f, rf != f
            bst = lgb.train(prm, lgb.Dataset(M[tr_], y[tr_], init_score=base[tr_]), 200)
            out[te_] = bst.predict(M[te_], raw_score=True) + base[te_]
        return out

    def score(s):
        return np.argsort(s, kind="stable"), roc_auc_score(y, s), within_ev(s.reshape(-1, 10)[has], Yh)

    ob, gb, wb = score(base)
    oc, gc, wc = score(run([]))
    gb_b = np.array([wauc(ob, y, w) for w in Bw]); gc_b = np.array([wauc(oc, y, w) for w in Bw])
    m, lo, hi = ci(wc - wb); d = gc_b - gb_b
    print(f"  control (no group) vs p_lgb: global {gc - gb:+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}], "
          f"within {m:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    for g, cs in groups.items():
        o_, gg, ww = score(run(cs))
        d = np.array([wauc(o_, y, w) for w in Bw]) - gc_b; m, lo, hi = ci(ww - wc)
        print(f"  + {g:36s} vs control: global {gg - gc:+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}], "
              f"within {m:+.5f} [{lo:+.5f}, {hi:+.5f}]", flush=True)


if __name__ == "__main__":
    {"describe": describe, "test": test}[sys.argv[1]]()
