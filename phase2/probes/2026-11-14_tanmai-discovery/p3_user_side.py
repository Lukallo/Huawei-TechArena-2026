"""P3: two user-side angles not in runs 1-5.
 (a) mainstreamness persistence: does a user who picked the top-CTR item in past clicked slates do so again?
     (if yes, contrarian users -> offer the 2nd item). Split-half by time, per-user rate corr + held-out slate_acc of a
     per-user switch.
 (b) skip penalty: an item this user was SHOWN and did NOT click before -> chosen less in a later clicked slate?
     Effect vs CTR expectation, M fitted on the fit period only, applied to the held-out slates; shuffled-user control.
python p3_user_side.py A|B"""
import sys
import numpy as np
import common6 as C

sp = sys.argv[1] if len(sys.argv) > 1 else "A"
h = C.load()
t_cut, t_end = C.split(h, sp)
u, i, ts, y = (h[c].to_numpy() for c in ("user_id", "item_id", "timestamp", "clicked"))
n_items = int(i.max()) + 1
d = C.heldout(h, t_cut, t_end, need_hist=False)
clk, imp, ctr = C.item_stats(h, t_cut)
z = C.pick(d["cand"], ctr)
hit = C.top_hit(z, d["cpos"])
print(f"split {sp}: held-out clicked slates {len(hit):,}; CTR20 slate_acc {hit.mean():.4f}")

# ---- (b) skip penalty
pre = ts < t_cut
key_skip = set(zip(u[pre & (y == 0)].tolist(), i[pre & (y == 0)].tolist()))
key_clk = set(zip(u[pre & (y == 1)].tolist(), i[pre & (y == 1)].tolist()))


def skipmask(users, cand, ks, kc):
    return np.array([[(uu, int(c)) in ks and (uu, int(c)) not in kc if c >= 0 else False for c in row]
                     for uu, row in zip(users.tolist(), cand)])


# M from the fit period only: clicked slates in the last 40% of the fit period, skips before that sub-cut
ev_t = np.unique(ts[pre])
sub_cut = np.quantile(ts[pre], 0.6)
d_fit = C.heldout(h.filter(h["timestamp"] < t_cut), sub_cut, None, need_hist=False)
p2 = ts < sub_cut
ks2 = set(zip(u[p2 & (y == 0)].tolist(), i[p2 & (y == 0)].tolist()))
kc2 = set(zip(u[p2 & (y == 1)].tolist(), i[p2 & (y == 1)].tolist()))
clk2, imp2, ctr2 = C.item_stats(h, sub_cut)


def effect(dd, ctr_, S):
    """exactly-one-skipped-item slates: observed P(chosen) vs MNL-on-CTR expectation; log M by grid ML."""
    one = S.sum(1) == 1
    a = np.where(dd["cand"] >= 0, ctr_[np.maximum(dd["cand"], 0)], 0.0)
    a = a / (1 - a)
    j = S[one].argmax(1)
    A = a[one]; cp = dd["cpos"][one]
    exp = A[np.arange(len(A)), j] / A.sum(1)
    obs = (cp == j).astype(float)
    best = None
    for lm in np.linspace(-2, 1.5, 71):
        w = A.copy(); w[np.arange(len(A)), j] *= np.exp(lm)
        ll = np.log(w[np.arange(len(A)), cp] / w.sum(1)).sum()
        if best is None or ll > best[1]:
            best = (lm, ll)
    return one.sum(), obs.mean(), exp.mean(), best[0]


S_fit = skipmask(d_fit["users"], d_fit["cand"], ks2, kc2)
n1, o1, e1, lm = effect(d_fit, ctr2, S_fit)
print(f"(b) fit period: slates with exactly one prior-skipped item {n1}, P(chosen) {o1:.3f} vs CTR-MNL expectation "
      f"{e1:.3f}; ML log M = {lm:+.2f} (M {np.exp(lm):.2f})")
S = skipmask(d["users"], d["cand"], key_skip, key_clk)
n2, o2, e2, lm2 = effect(d, ctr, S)
print(f"(b) held-out: slates with a prior-skipped item {int((S.sum(1) > 0).sum())} ({(S.sum(1) > 0).mean():.3%}), exactly one {n2}, "
      f"P(chosen) {o2:.3f} vs expectation {e2:.3f} (held-out ML log M {lm2:+.2f}, diagnostic only)")
z2 = np.log(np.maximum(z, 1e-9)) + lm * S
hit2 = C.top_hit(np.where(np.isfinite(z), z2, -np.inf), d["cpos"])
rng = np.random.default_rng(3)
uu = np.unique(d["users"]); mp = dict(zip(uu.tolist(), rng.permutation(uu).tolist()))
Ssh = skipmask(np.array([mp[x] for x in d["users"].tolist()]), d["cand"], key_skip, key_clk)
z3 = np.log(np.maximum(z, 1e-9)) + lm * Ssh
hit3 = C.top_hit(np.where(np.isfinite(z), z3, -np.inf), d["cpos"])
se = C.boot(d["users"], [hit2 - hit, hit3 - hit])
print(f"(b) slate_acc CTR x M(skipped) - CTR: {(hit2 - hit).mean():+.4f} ± {se[0]:.4f}; shuffled-user control "
      f"{(hit3 - hit).mean():+.4f} ± {se[1]:.4f}")
# prevalence in the pick: share of users whose top-CTR item (by clicks>0) at the cut was shown-and-skipped by them
top = np.argsort(-ctr)[:20]
users_all = np.unique(u)
share = np.mean([any((x, int(t)) in key_skip for t in top[:1]) for x in users_all.tolist()])
share5 = np.mean([np.mean([(x, int(t)) in key_skip for t in top[:5]]) for x in users_all.tolist()])
print(f"(b) prevalence: users who skipped the #1 CTR item before the cut {share:.3%}; mean share of top-5 skipped {share5:.3%}")

# ---- (a) mainstreamness persistence (fit-period clicked slates vs held-out)
a_fit = C.top_hit(C.pick(d_fit["cand"], ctr2), d_fit["cpos"])
rate_u = {}
for x, v in zip(d_fit["users"].tolist(), a_fit):
    rate_u.setdefault(x, []).append(v)
past = np.array([np.mean(rate_u[x]) if x in rate_u else np.nan for x in d["users"].tolist()])
npast = np.array([len(rate_u.get(x, [])) for x in d["users"].tolist()])
ok = npast >= 2
r = np.corrcoef(past[ok], hit[ok])[0, 1]
print(f"(a) users with >=2 fit-period clicked slates: {ok.sum()} held-out slates; corr(past top-CTR rate, held-out "
      f"top-CTR hit) {r:+.4f} (null SE ~{1 / np.sqrt(ok.sum()):.4f})")
for lo, hi in ((0, 0.34), (0.34, 0.67), (0.67, 1.01)):
    m = ok & (past >= lo) & (past < hi)
    print(f"   past rate [{lo:.2f},{hi:.2f}): n {m.sum()}, held-out CTR-top hit {hit[m].mean():.3f}")
