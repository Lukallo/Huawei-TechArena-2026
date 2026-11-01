"""Fresh-eyes diag 6 (Fable): size of the TARGETS=all own-history mismatch. For frames c = day 1, 2, 3 (val setup) and
targets in [c, c + 1 day), the share of target events / rows whose own history holds clicks at or after c (which an
eval-like first event never has), and the share of candidate rows whose repeat flag flips if the history is cut at c.
"""
import numpy as np

T0, DAY = 1737331200, 86400
T = dict(np.load("data/train.npz"))
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
r_ev, r_item, y = T["r_ev"], T["r_item"], T["r_click"]
rs = np.r_[0, np.flatnonzero(np.diff(r_ev) != 0) + 1]
start = np.empty(len(e_ts), np.int64); start[r_ev[rs]] = rs
for d in (1, 2, 3, 6):
    c = T0 + d * DAY
    w = np.flatnonzero((e_ts >= c) & (e_ts < c + DAY))
    o = np.lexsort((e_ts[w], e_user[w])); w = w[o]
    first = np.r_[True, e_user[w][1:] != e_user[w][:-1]]
    nf = w[~first]
    ln = h_off[nf + 1] - h_off[nf]
    post = np.array([(h_ts[h_off[e]:h_off[e + 1]] >= c).sum() for e in nf])
    # repeat flips
    flips = 0; pos_flip = 0
    for e, p in zip(nf[post > 0], post[post > 0]):
        hi = h_item[h_off[e]:h_off[e + 1]]; ht = h_ts[h_off[e]:h_off[e + 1]]
        old = set(hi[ht < c].tolist()); new = set(hi[ht >= c].tolist()) - old
        cand = r_item[start[e]:start[e] + 10]; yy = y[start[e]:start[e] + 10]
        f = np.isin(cand, list(new)); flips += f.sum(); pos_flip += yy[f].sum()
    nrows = 10 * len(w)
    print(f"day {d}: targets {len(w):,} events, non-first {len(nf):,} ({len(nf)/len(w):.3f}); non-first with post-c clicks "
          f"{(post>0).mean():.3f} (mean {post.mean():.2f}); repeat-flag flips {flips:,} rows = {flips/nrows:.4f} of target rows, "
          f"positives among them {pos_flip:,} ({pos_flip/max(1,y[np.concatenate([np.arange(start[e], start[e]+10) for e in w])].sum()):.4f} of target positives)")
