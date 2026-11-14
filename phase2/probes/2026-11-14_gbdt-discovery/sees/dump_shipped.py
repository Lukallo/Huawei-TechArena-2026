"""Fit the SHIPPED lane-A LightGBM exactly as phase2/offer/catboost_run.py does (train = events before the cut,
test = the rest) and dump its p(click) for every test slate row, so new features can be paired against it.
usage: dump_shipped.py TRAIN_FRAC OUT.npz   (0.8 = the brief's split; 0.64 = inner split used to fit blend weights)"""
import sys, numpy as np
R = '/home/user/Huawei-TechArena-2026'; sys.path[:0] = [R + '/phase2/offer', R]
import catboost_run as cr, offer
frac, out = float(sys.argv[1]), sys.argv[2]; hi = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
rows, ukeys, ikeys, cat, fmt = cr.load(R + '/data/round-1/phase-2-round-1-input')
evs = np.flatnonzero(np.bincount(rows.event[rows.clicked >= 0], minlength=len(rows.ev_ts)) > 0)
evs = evs[np.argsort(rows.ev_ts[evs], kind='stable')]
cut = int(rows.ev_ts[evs[int(frac * len(evs))]]); cut_hi = int(rows.ev_ts[evs[min(int(hi * len(evs)), len(evs) - 1)]]) + (hi >= 1.0)
tr = rows.subset_events(evs[rows.ev_ts[evs] < cut]); te = rows.subset_events(evs[(rows.ev_ts[evs] >= cut) & (rows.ev_ts[evs] < cut_hi)])
m = offer.OfferModel(lib='lgb', device='cpu', seed=0, max_rounds=3000).fit(tr, t_end=cut)
clicks, negs = offer.logs_from_rows(tr, te); hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
S, Y = cr.slates(te); P = m.score(hs, S); ok = S >= 0
mixed = [r for r in range(len(S)) if 0 < Y[r][ok[r]].sum() < ok[r].sum()]
from toolkit import valid
per = np.array([valid.AUC(Y[r][ok[r]], P[r][ok[r]])() for r in mixed])
one = np.flatnonzero(Y.sum(1) == 1)
print(f'frac {frac} cut {cut} test events {len(S)} one-click {len(one)} wAUC {per.mean():.4f} +- {per.std(ddof=1)/np.sqrt(len(per)):.4f} top1 {(Y[one, np.argmax(np.where(ok,P,-np.inf)[one], 1)] == 1).mean():.4f}')
ik = np.asarray(ikeys); uk = np.asarray(ukeys)
np.savez(out, S=S, Y=Y, P=P, ts=te.ev_ts, user=uk[te.ev_user].astype(str), items=ik.astype(str), cut=cut, feats=np.array(m.features))
print('features', m.features)
