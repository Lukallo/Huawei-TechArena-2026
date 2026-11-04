# CYCLE_FABLE5 pre-checks (read-only on data; < 2 min): (1) slate templates: exact / near-duplicate slates across events;
# (2) item x user-propensity-bucket CTR interaction: excess variance beyond binomial, real vs twin.
import numpy as np, time, os, sys
t0 = time.time()
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
def load(p):
    z = np.load(p); return {k: z[k] for k in z.files}
def slates(T):
    o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10).astype(np.int64)
    y = T['r_click'][o].reshape(-1, 10); return cand, y
T = load('data/train.npz'); cand, y = slates(T); e_ts, e_user = T['e_ts'], T['e_user'].astype(np.int64)
hc = y.max(1); pre = e_ts < C4
# val proxy = first event at/after C4 per user (same def as pool val)
post = np.flatnonzero(e_ts >= C4); o2 = np.lexsort((e_ts[post], e_user[post])); ps = post[o2]
first = np.ones(len(ps), bool); first[1:] = e_user[ps][1:] != e_user[ps][:-1]; val = ps[first]
print(f'[{time.time()-t0:.0f}s] events {len(cand):,}, pre-C4 {pre.sum():,}, val-proxy {len(val):,}, has-click {hc.mean():.3f}')

# ---- (1) exact duplicate slates (sorted 10-tuple) over all events, and within pre-C4
S = np.sort(cand, 1); key = np.ascontiguousarray(S).view(np.dtype((np.void, 80))).ravel()
u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
print(f'(1) exact duplicate slates: distinct {len(u):,} of {len(cand):,}; events whose slate appears >1 times: {(cnt[inv] > 1).mean():.4%}; max multiplicity {cnt.max()}')
dup_in_slate = (np.diff(S, axis=1) == 0).any(1).mean(); print(f'    slates with a repeated item inside: {dup_in_slate:.4%}')
# near-duplicate: max overlap of a val slate with any pre-C4 slate of a DIFFERENT user (inverted index over items), 4000-event sample
pe = np.flatnonzero(pre); flat_items = cand[pe].ravel(); flat_ev = np.repeat(pe, 10)
oi = np.argsort(flat_items, kind='stable'); items_s = flat_items[oi]; ev_s = flat_ev[oi]; off = np.searchsorted(items_s, np.arange(NI + 1))
rng = np.random.default_rng(0); samp = rng.choice(val, 4000, replace=False); mo = np.zeros(len(samp), int); mo_same = np.zeros(len(samp), int)
for j, e in enumerate(samp):
    evs = np.concatenate([ev_s[off[i]:off[i + 1]] for i in cand[e]])
    if len(evs) == 0: continue
    ue, c = np.unique(evs, return_counts=True); other = e_user[ue] != e_user[e]
    mo[j] = c[other].max() if other.any() else 0; mo_same[j] = c[~other].max() if (~other).any() else 0
print(f'    near-dup (4000 val slates): max shared items with any pre-C4 slate of another user: dist of max overlap ' + ' '.join(f'{k}:{(mo==k).mean():.3f}' for k in range(0, 11)))
print(f'    same user: >=3 shared {(mo_same>=3).mean():.3f}, >=5 {(mo_same>=5).mean():.3f}')
print(f'[{time.time()-t0:.0f}s]')

# ---- (2) item x user-propensity-bucket CTR interaction (pre-C4 events only; propensity from the user's OTHER pre-C4 events is
# approximated by the user's full pre-C4 rate with >= 8 events; LOO-corrected per event below)
def inter(cand, y, hc, e_user, pre, tag):
    pe = np.flatnonzero(pre); n_u = np.bincount(e_user[pe], minlength=NU).astype(float); k_u = np.bincount(e_user[pe], weights=hc[pe], minlength=NU)
    ok = n_u >= 8; r_u = np.full(NU, np.nan); r_u[ok] = k_u[ok] / n_u[ok]
    # per event LOO rate (exclude the event's own has-click), bucket by terciles of the LOO rate
    ev = pe[ok[e_user[pe]]]; uu = e_user[ev]; loo = (k_u[uu] - hc[ev]) / (n_u[uu] - 1)
    q = np.nanpercentile(loo, [33.3, 66.7]); b = np.digitize(loo, q)   # 0 low, 1 mid, 2 high propensity
    rows_i = cand[ev].ravel(); rows_y = y[ev].ravel().astype(float); rows_b = np.repeat(b, 10)
    keyib = rows_i * 3 + rows_b; n_ib = np.bincount(keyib, minlength=NI * 3).reshape(NI, 3); k_ib = np.bincount(keyib, weights=rows_y, minlength=NI * 3).reshape(NI, 3)
    n_i = n_ib.sum(1); k_i = k_ib.sum(1); sel = (n_ib.min(1) >= 60)
    p_b = k_ib.sum(0) / n_ib.sum(0)                 # bucket CTR (per row)
    # per item: logit CTR in the high bucket minus low bucket, minus the population gap; excess variance beyond binomial
    def lg(k, n): p = (k + 0.5) / (n + 1); return np.log(p / (1 - p))
    d = (lg(k_ib[sel, 2], n_ib[sel, 2]) - lg(k_ib[sel, 0], n_ib[sel, 0])) - (np.log(p_b[2] / (1 - p_b[2])) - np.log(p_b[0] / (1 - p_b[0])))
    p2 = (k_ib[sel, 2] + 0.5) / (n_ib[sel, 2] + 1); p0 = (k_ib[sel, 0] + 0.5) / (n_ib[sel, 0] + 1)
    se2 = 1 / (n_ib[sel, 2] * p2 * (1 - p2)) + 1 / (n_ib[sel, 0] * p0 * (1 - p0))
    exc = d.var() - se2.mean()
    # multiplicative check: does the item's CTR ratio high/low depend on the item's overall CTR? (a pure c_u world: ratio constant in logit? no:
    # in MNL-with-outside, P(any) differs by user but the within-share is user-taste only -> item CTR_b = P(any|b) * share_i: ratio constant.)
    ratio = (k_ib[sel, 2] / n_ib[sel, 2]) / np.maximum(k_ib[sel, 0] / n_ib[sel, 0], 1e-6); ctr_i = k_i[sel] / n_i[sel]
    cr = np.corrcoef(np.log(ratio), np.log(ctr_i))[0, 1]
    print(f'(2) {tag}: items with >=60 showings in every bucket {sel.sum():,}; bucket CTR per row low/mid/high {p_b.round(4)}; '
          f'per-item logit gap (high-low) sd {d.std():.3f}, binomial sd {np.sqrt(se2.mean()):.3f}, EXCESS var {exc:+.4f} ({"real heterogeneity" if exc > 0.01 else "none"}); corr(log ratio, log item CTR) {cr:+.3f}')
    return exc
inter(cand, y, hc, e_user, pre, 'REAL')
if os.path.exists('work_c4/twin3/train.npz'):
    W = load('work_c4/twin3/train.npz'); cw, yw = slates(W); hcw = yw.max(1); inter(cw, yw, hcw, W['e_user'].astype(np.int64), W['e_ts'] < C4, 'TWIN3')
print(f'[{time.time()-t0:.0f}s] done')
