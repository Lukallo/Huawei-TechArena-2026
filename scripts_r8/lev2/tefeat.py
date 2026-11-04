# Target-encoding / ID-cross feature view (no embeddings) for a cheap LightGBM member.
# feats(T, src, rows, cut, grp): every label/impression statistic uses train rows with ts < cut only;
# per-row history = the row's own event history (h_ts < event ts), as given in the data.
import numpy as np
NU, NI = 54456, 50000
T0 = 1737331200

def grp_fit(T, cut, G=20, seed=0):
    """Label-free item groups from impressions < cut + warm-up history clicks (NMF-KL)."""
    import scipy.sparse as sp
    from sklearn.decomposition import NMF
    rts = T["e_ts"][T["r_ev"]]; m = rts < cut
    hm = T["h_ts"] < min(cut, T0)
    hu = np.repeat(T["e_user"], np.diff(T["h_off"]))[hm]
    M = sp.csr_matrix((np.ones(m.sum() + hm.sum(), np.float32), (np.r_[T["r_user"][m], hu], np.r_[T["r_item"][m], T["h_item"][hm]])), shape=(NU, NI))
    M.data = np.log1p(M.data)
    H = NMF(G, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=120, random_state=seed).fit(M).components_
    return (H / np.maximum(H.sum(1, keepdims=True), 1e-12)).argmax(0)

def first_rows(T, lo, hi):
    """rows of each user's first event in [lo, hi)."""
    ets = T["e_ts"]; e = np.where((ets >= lo) & (ets < hi))[0]
    e = e[np.lexsort((ets[e], T["e_user"][e]))]; _, k = np.unique(T["e_user"][e], return_index=True); fe = np.sort(e[k])
    ev = T["r_ev"]; mask = np.isin(ev, fe); return np.where(mask)[0]

def feats(T, src, rows, cut, g):
    G = g.max() + 1
    ev_all = T["r_ev"]; rts = T["e_ts"][ev_all]; pre = rts < cut
    it, us, y = T["r_item"][pre], T["r_user"][pre], T["r_click"][pre].astype(float)
    tsp = rts[pre]; tbp = T["e_tb"][ev_all][pre]; dtp = T["e_dt"][ev_all][pre]
    g0 = y.mean()
    e = src["r_ev"][rows]; u = src["r_user"][rows]; i = src["r_item"][rows]; ts = src["e_ts"][e]; tb = src["e_tb"][e].astype(int); dt = src["e_dt"][e].astype(int)
    F = {}
    F["delay_h"] = (ts - cut) / 3600.; F["tb"] = tb; F["dt"] = dt
    # item
    n_i = np.bincount(it, minlength=NI).astype(float); c_i = np.bincount(it, weights=y, minlength=NI)
    ctr_i = (c_i + 50 * g0) / (n_i + 50)
    F["i_limp"] = np.log1p(n_i)[i]; F["i_lclk"] = np.log1p(c_i)[i]; F["i_lctr"] = np.log(ctr_i)[i]
    m24 = tsp >= cut - 86400
    n24 = np.bincount(it[m24], minlength=NI); c24 = np.bincount(it[m24], weights=y[m24], minlength=NI)
    F["i_lctr24"] = np.log((c24 + 30 * ctr_i) / (n24 + 30))[i]; F["i_limp24"] = np.log1p(n24)[i]
    lc = np.full(NI, cut - 10 * 86400.); np.maximum.at(lc, it[y > 0], tsp[y > 0]); F["i_hlc"] = np.log1p((ts - lc[i]) / 3600.)
    for nm, ctx, nc in (("tb", tbp, 4), ("dt", dtp, 8)):
        k = it * nc + ctx; cc = np.bincount(k, weights=y, minlength=NI * nc); nn = np.bincount(k, minlength=NI * nc)
        pr = np.repeat(ctr_i, nc); lift = np.log((cc + 100 * pr) / (nn + 100)) - np.log(pr)
        F["i_x_" + nm] = lift[i * nc + (tb if nm == "tb" else dt)]
    gi = g[it]; kg = gi * 4 + tbp; cg = np.bincount(kg, weights=y, minlength=G * 4); ng = np.bincount(kg, minlength=G * 4)
    pg = np.repeat(np.bincount(gi, weights=y, minlength=G) / np.maximum(np.bincount(gi, minlength=G), 1), 4)
    F["g_x_tb"] = (np.log((cg + 300 * pg) / (ng + 300)) - np.log(pg))[g[i] * 4 + tb]
    # user
    pe = np.unique(ev_all[pre]); eu = T["e_user"][pe]
    ne_u = np.bincount(eu, minlength=NU).astype(float)
    ce_u = np.bincount(eu, weights=np.bincount(ev_all[pre], weights=y, minlength=len(T["e_ts"]))[pe] > 0, minlength=NU)
    n_u = np.bincount(us, minlength=NU).astype(float); c_u = np.bincount(us, weights=y, minlength=NU)
    F["u_nev"] = np.log1p(ne_u)[u]; F["u_anyrate"] = ((ce_u + 2 * 0.45) / (ne_u + 2))[u]
    ctr_u = (c_u + 20 * g0) / (n_u + 20); F["u_lctr"] = np.log(ctr_u)[u]
    le = np.full(NU, cut - 10 * 86400.); np.maximum.at(le, eu, T["e_ts"][pe]); F["u_hle"] = np.log1p((ts - le[u]) / 3600.)
    ku = us * 4 + tbp; cu = np.bincount(ku, weights=y, minlength=NU * 4); nu4 = np.bincount(ku, minlength=NU * 4)
    pu = np.repeat(ctr_u, 4); F["u_x_tb"] = (np.log((cu + 30 * pu) / (nu4 + 30)) - np.log(pu))[u * 4 + tb]
    # user x group (pre-cut labels) lift
    kug = us * G + gi; cug = np.bincount(kug, weights=y, minlength=NU * G); nug = np.bincount(kug, minlength=NU * G)
    gctr = np.bincount(gi, weights=y, minlength=G) / np.maximum(np.bincount(gi, minlength=G), 1)
    pri = (ctr_u[:, None] * gctr[None, :] / g0).ravel()
    F["ug_lift"] = (np.log((cug + 20 * pri) / (nug + 20)) - np.log(pri))[u * G + g[i]]
    F["ug_nimp"] = np.log1p(nug[u * G + g[i]])
    # user-item impressions / clicks pre-cut
    key = us.astype(np.int64) * NI + it; tk = u.astype(np.int64) * NI + i
    uk, inv = np.unique(key, return_inverse=True); ci = np.bincount(inv, weights=y); ni = np.bincount(inv)
    p = np.searchsorted(uk, tk); p = np.clip(p, 0, len(uk) - 1); hit = uk[p] == tk
    F["ui_imp"] = np.where(hit, ni[p], 0.); F["ui_clk"] = np.where(hit, ci[p], 0.)
    # own-history features
    ho = src["h_off"]; ue_, einv = np.unique(e, return_inverse=True)
    lens = ho[ue_ + 1] - ho[ue_]; hidx = np.concatenate([np.arange(ho[x], ho[x + 1]) for x in ue_]) if len(ue_) else np.array([], int)
    hev = np.repeat(np.arange(len(ue_)), lens); hit_ = src["h_item"][hidx]; hts = src["h_ts"][hidx]
    F["h_len"] = np.log1p(lens)[einv]
    lastts = np.full(len(ue_), np.nan); np.fmax.at(lastts, hev, hts.astype(float)); F["h_since_last"] = np.log1p(np.clip((ts - np.nan_to_num(lastts[einv], nan=ts - 1e7)) / 3600., 0, None))
    hk = hev.astype(np.int64) * NI + hit_; rk = einv.astype(np.int64) * NI + i
    hku, hc = np.unique(hk, return_counts=True); p = np.clip(np.searchsorted(hku, rk), 0, max(len(hku) - 1, 0)); hh = (hku[p] == rk) if len(hku) else np.zeros(len(rk), bool)
    F["in_hist"] = np.where(hh, hc[p], 0)
    lt = np.full(len(hku), -1e12);
    if len(hku):
        pos = np.searchsorted(hku, hk); np.maximum.at(lt, pos, hts.astype(float))
    F["in_hist_age"] = np.where(hh, np.log1p(np.clip((ts - lt[p]) / 3600., 0, None)), 9.)
    # history group share (recency weighted, half-life 3 d) of the candidate's group
    w = np.exp(-(src["e_ts"][ue_][hev] - hts) / (3 * 86400.))
    gs = np.zeros((len(ue_), G)); np.add.at(gs, (hev, g[hit_]), w); tot = gs.sum(1)
    sh = (gs + 1.0 / G) / (tot[:, None] + 1.0)
    F["h_gshare"] = np.log(sh[einv, g[i]] * G)
    gs2 = np.zeros((len(ue_), G)); np.add.at(gs2, (hev, g[hit_]), 1.); sh2 = (gs2 + 0.5 / G) / (gs2.sum(1)[:, None] + 0.5)
    F["h_gshare_all"] = np.log(sh2[einv, g[i]] * G)
    # slate-relative (within event)
    eu_, sinv = np.unique(e, return_inverse=True); cnt = np.bincount(sinv)
    for k in ("i_lctr", "i_limp", "ug_lift", "h_gshare", "i_x_tb", "i_lctr24"):
        mu = np.bincount(sinv, weights=F[k]) / cnt; F[k + "_W"] = F[k] - mu[sinv]
    F["s_mean_lctr"] = (np.bincount(sinv, weights=F["i_lctr"]) / cnt)[sinv]
    F["s_max_gshare"] = None
    mx = np.full(len(eu_), -1e9); np.maximum.at(mx, sinv, F["h_gshare"]); F["s_max_gshare"] = mx[sinv]
    names = list(F.keys()); X = np.column_stack([np.asarray(F[k], dtype=np.float32) for k in names])
    return X, names
