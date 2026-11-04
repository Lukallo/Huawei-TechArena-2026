"""Fresh eyes R2: label-free event features for val (cutoff day 4), d6 (cutoff day 6) and eval (cutoff day 7).
Everything uses only train events/impressions with ts < cutoff plus the event's own slate/history. Saves fe2/r2_feats.npz."""
import numpy as np
t = dict(np.load("data/train.npz")); e = dict(np.load("data/eval.npz")); z = np.load("data/r8/pool_r6_rg.npz")
T0 = int(t["e_ts"].min()); D = 86400
ets, eu = t["e_ts"], t["e_user"]; rev, ritem, rclk = t["r_ev"], t["r_item"], t["r_click"]
o = np.lexsort((ets, eu)); su, sts = eu[o], ets[o]
nit = int(max(ritem.max(), e["r_item"].max(), t["h_item"].max(), e["h_item"].max())) + 1
rts = ets[rev]
def build(evs, ts, users, hoff, hts, slate_items, cut):
    C = T0 + cut * D
    # prior events of user before C
    lo = np.searchsorted(su * 0 + 0, 0)  # placeholder
    key = su.astype(np.int64) * 10**10 + sts
    a = np.searchsorted(key, users.astype(np.int64) * 10**10); b = np.searchsorted(key, users.astype(np.int64) * 10**10 + C)
    nprior = b - a
    last_ev = np.where(nprior > 0, sts[np.maximum(b - 1, 0)], -1)
    first_ev = np.where(nprior > 0, sts[np.minimum(a, len(sts) - 1)], -1)
    hl = np.diff(hoff); last_clk = np.where(hl > 0, hts[np.maximum(hoff[1:] - 1, 0)], -1)
    m = rts < C
    imp = np.bincount(ritem[m], minlength=nit).astype(float); clk = np.bincount(ritem[m], weights=rclk[m], minlength=nit)
    fs = np.full(nit, np.inf); np.minimum.at(fs, ritem[m], rts[m])
    imp_r = np.bincount(ritem[m & (rts >= C - D)], minlength=nit).astype(float)  # last 24h
    S = slate_items  # (n,10)
    f = dict(
        gap=(ts - C) / D, hour=(ts % D) // 3600, dow=((ts - T0) // D) % 7,
        nprior=nprior, nhist=hl, d_last_ev=np.where(nprior > 0, (ts - last_ev) / D, np.nan),
        d_last_clk=np.where(hl > 0, (ts - last_clk) / D, np.nan), tenure=np.where(nprior > 0, (C - first_ev) / D, np.nan),
        newuser=(nprior == 0).astype(float),
        pop_mean=np.log1p(imp[S]).mean(1), pop_r_mean=np.log1p(imp_r[S]).mean(1),
        ctr_mean=((clk[S] + 1) / (imp[S] + 20)).mean(1), newitem_frac=(imp[S] == 0).mean(1),
        age_mean=np.where(np.isfinite(fs[S]), (C - fs[S]) / D, 0).mean(1),
        pop_sd=np.log1p(imp[S]).std(1))
    return f
def slates(rev_, ritem_, evs):
    # rows of each event, sorted by event; returns (n,10) items in order of evs
    o = np.argsort(rev_, kind="stable"); r = o.reshape(-1, 10)
    evo = rev_[r[:, 0]]; pos = np.searchsorted(evo, evs)
    return ritem_[r[pos]]
out = {}
for name, rows, cut in (("va", z["va_rowidx"], 4), ("d6", np.load("data/r8/d6/box5_d6_rows.npy"), 6)):
    ev_r = rev[rows]; evs = np.unique(ev_r)
    S = slates(rev[rows], ritem[rows], evs)
    f = build(evs, ets[evs], eu[evs], np.r_[0, np.cumsum(np.diff(t["h_off"])[evs])], None, S, cut) if False else None
    hl = np.diff(t["h_off"])[evs]; hoff = np.r_[0, np.cumsum(hl)]
    idx = np.concatenate([np.arange(t["h_off"][x], t["h_off"][x + 1]) for x in evs]) if len(evs) else np.array([], int)
    hts = t["h_ts"][idx]
    f = build(evs, ets[evs], eu[evs], hoff, hts, S, cut)
    for k, v in f.items(): out[f"{name}_{k}"] = v
    out[f"{name}_evs"] = evs
evs = np.arange(len(e["e_ts"])); S = slates(e["r_ev"], e["r_item"], evs)
f = build(evs, e["e_ts"], e["e_user"], e["h_off"], e["h_ts"], S, 7)
for k, v in f.items(): out[f"ev_{k}"] = v
np.savez("fe2/r2_feats.npz", **out)
