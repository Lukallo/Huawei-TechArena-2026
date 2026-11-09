#!/usr/bin/env python3
"""A+B blend test: lane A's GBDT offer scorer (phase2/offer) + lane B's SASRec, on make_synth data.

    python phase2/sasrec/blend_ab.py --data SYNTH_DIR [--skips 1 --loss full --maxlen 50 --epochs 20]
           [--ledger L.jsonl --name NAME] [--out result.json]

Protocol (pre-registered in phase2/sasrec/README.md, "A+B blend"):
  dev:   fit A and B on train.csv rows before cut - 2 days; choose the blend weight w (grid 0..1 step 0.05) on the
         train.csv slates of the last 2 days by global AUC: logit blend (1-w) logit(p_A) + w z_B, rank blend
         (1-w) rank(p_A) + w rank(z_B) (global percentile ranks).
  test:  refit A and B on all of train.csv; score the evaluation events (one slate per user, eval_labels.csv).
         (1) global AUC, gate vs A alone (toolkit/valid.py: user groups, select / confirm halves, noise = measured
             cost of a shuffled z_B at the chosen w);
         (2) single-offer expected chosen rate (the listener of test_offer.py, truth.npz used ONLY there): argmax over
             lane A's 50 candidates by A vs by the blend; gated the same way (noise = loss with z_B shuffled).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("N_THREADS", "2")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "phase2", "offer")]
import torch  # noqa: E402

torch.set_num_threads(int(os.environ["N_THREADS"]))
import offer  # noqa: E402
import sasrec as S  # noqa: E402
from toolkit import valid  # noqa: E402

DAY = 86400


class Mean:
    """valid.py metric: weighted mean of per-row values (here: per-user expected chosen probability)."""
    higher_is_better = True

    def __init__(self, y, pred):
        self.v = np.asarray(pred, float)

    def __call__(self, w=None):
        return float(self.v.mean() if w is None else (self.v * w).sum() / w.sum())


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def prank(x):
    from scipy.stats import rankdata
    x = np.asarray(x, float)
    out = np.full(x.shape, -np.inf)
    f = np.isfinite(x)
    out[f] = rankdata(x[f]) / f.sum()
    return out


def blend(kind, a, b, w):
    """a = lane A p(click), b = SASRec logit; -inf stays -inf."""
    if kind == "logit":
        z = (1 - w) * logit(a) + w * b
    else:
        z = (1 - w) * prank(a) + w * prank(b)
    return np.where(np.isfinite(a) & np.isfinite(b), z, -np.inf)


def add_skips(rows, meta, hs, n_skip, seed=0, max_slates=60):
    """Typed histories: + (item, t, 0) for up to n_skip random shown-not-clicked items of each of the user's slates
    in `rows` strictly before t, for every (user, t) in meta. Mirrors build_sequences(skips=n_skip)."""
    if not n_skip:
        return hs
    rng = np.random.default_rng(seed + 7919)
    o = np.lexsort((np.arange(len(rows.event)), rows.event))
    starts = np.r_[0, np.cumsum(np.bincount(rows.event, minlength=len(rows.ev_ts)))]
    by_u = {}
    for e in np.argsort(rows.ev_ts, kind="stable"):
        by_u.setdefault(int(rows.ev_user[e]), []).append(e)
    tl = {u: rows.ev_ts[np.array(v)] for u, v in by_u.items()}
    out = []
    for (u, t), h in zip(meta, hs):
        evs = by_u.get(u, [])
        j = int(np.searchsorted(tl[u], t, side="left")) if evs else 0
        extra = []
        for e in evs[max(0, j - max_slates):j]:
            r = o[starts[e]:starts[e + 1]]
            neg = rows.item[r][rows.clicked[r] == 0]
            if len(neg):
                pick = rng.choice(len(neg), min(n_skip, len(neg)), replace=False)
                extra += [(int(i), int(rows.ev_ts[e]), 0) for i in neg[pick]]
        out.append(h + extra)
    return out


def meta(rows, events):
    return [(int(rows.ev_user[e]), int(rows.ev_ts[e])) for e in events]


def slate_matrix(rows, ev):
    o = np.lexsort((np.arange(len(rows.event)), rows.event))
    sz = np.bincount(rows.event, minlength=len(rows.ev_ts))
    assert (sz == sz[0]).all()
    return rows.item[o].reshape(-1, sz[0])[ev], rows.clicked[o].reshape(-1, sz[0])[ev]


def fit_b(df, before, vocab, a):
    """Seed bag of SASRec models (seeds a.seed .. a.seed + a.bag - 1). Returns (list of models, seconds)."""
    seq = S.build_sequences(df, before=before, item_vocab=vocab, maxlen=a.maxlen, skips=a.skips, verbose=False)
    t = time.time()
    ms = [S.fit(seq, epochs=a.epochs, loss=a.loss, seed=a.seed + k, verbose=False, dev=torch.device("cpu"),
                time_budget_s=a.budget) for k in range(a.bag)]
    return ms, time.time() - t


def fit_a(rows, t_end, a):
    return [offer.OfferModel(seed=a.seed + k).fit(rows, t_end=t_end) for k in range(a.bag)]


def score_a(As, hs, cand):
    """Bagged lane A: mean of the members' p(click)."""
    return np.mean([m.score(hs, cand) for m in As], 0)


def score_b(Bs, hs, cand):
    """Bagged SASRec: mean of the members' logits (u - c)."""
    return np.mean([S.score(m, hs, cand, out="logit") for m in Bs], 0)


def _listener(a, D, L, users, hs, hsB, As, B, w_star, out):
    """Single-offer chosen rate under the world in truth.npz (semi-synthetic on converted data)."""
    Tz = np.load(f"{D}/truth.npz")
    beta, gamma = float(Tz["params"][0]), float(Tz["params"][1])
    uidx = {s: k for k, s in enumerate(Tz["user_id"])}
    iidx = {s: k for k, s in enumerate(Tz["item_id"])}
    Ut = Tz["U"][[uidx[s] for s in L.user_ids[users]]]
    cu = Tz["cu"][[uidx[s] for s in L.user_ids[users]]]
    Vt = Tz["V"][[iidx[s] for s in L.item_ids]]
    H, _ = offer.pad_histories(hs)
    n = len(hs)

    def chosen(items):
        rep = (H == items[:, None]).any(1)
        z = beta * np.einsum("nd,nd->n", Ut, Vt[items]) + gamma * rep
        return 1 / (1 + np.exp(cu - z))

    cand = offer.candidates(hs, a.k)
    ca = score_a(As, hs, cand)
    cb = score_b(B, hsB, cand)
    rows = np.arange(n)
    pick = lambda s: cand[rows, np.argmax(np.where(cand >= 0, s, -np.inf), 1)]  # noqa: E731
    rA = chosen(pick(ca))
    rB = chosen(pick(np.where(cand >= 0, cb, -np.inf)))
    out["chosen_A"] = float(rA.mean()); out["chosen_B"] = float(rB.mean())
    rng = np.random.default_rng(0)
    for k in ("logit", "rank"):
        w = w_star[k]
        rX = chosen(pick(blend(k, ca, cb, w)))
        losses = []
        for _ in range(5):                       # noise: the same blend with z_B shuffled across all (user, cand)
            f = np.isfinite(cb)
            sh = cb.copy()
            if a.noise == "global":
                sh[f] = rng.permutation(cb[f])
            else:                                # within each user's own candidates
                for r_ in range(n):
                    fr = f[r_]
                    sh[r_, fr] = rng.permutation(cb[r_, fr])
            losses.append(rA.mean() - chosen(pick(blend(k, ca, sh, w))).mean())
        noise = max(0.0, float(np.mean(losses))) if w > 0 else 0.0
        v = valid.gate(np.zeros(n), rA, rX, users, metric=Mean, noise=noise, ledger=None, name=a.name + " [chosen]")
        se = (rX - rA).std(ddof=1) / np.sqrt(n)
        out[f"{k}_chosen"] = dict(w=w, chosen=float(rX.mean()), delta=float((rX - rA).mean()), se=float(se),
                                  noise=noise, verdict=v["verdict"], summary=v["summary"],
                                  changed_picks=float(np.mean(pick(blend(k, ca, cb, w)) != pick(ca))))
        print(f"chosen {k}: {v['summary']} (paired SE {se:.4f})", flush=True)
        if a.ledger:
            with open(a.ledger, "a") as fh:
                fh.write(json.dumps({"type": "result", "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "name": a.name + " [chosen]", "verdict": v["verdict"], "summary": v["summary"],
                                     "rerun": k == "rank"}) + "\n")


def main():
    import polars as pl
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--skips", type=int, default=0)
    ap.add_argument("--loss", default="sampled")
    ap.add_argument("--maxlen", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--name", default="A+B blend")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bag", type=int, default=1, help="seed bag size for both A and B (seeds seed..seed+bag-1)")
    ap.add_argument("--budget", type=float, default=None, help="SASRec time budget per fit (s)")
    ap.add_argument("--noise", choices=["global", "within-user"], default="global",
                    help="chosen-rate noise: shuffle z_B across all (user, cand) pairs or within each user's candidates")
    a = ap.parse_args()
    D = a.data
    T0 = time.time()
    L = offer.load_phase1([f"{D}/train.csv", f"{D}/evaluation.csv"], labels={f"{D}/evaluation.csv": f"{D}/eval_labels.csv"})
    tr, te = L.rows
    vocab = [str(x) for x in L.item_ids]
    df = pl.read_csv(f"{D}/train.csv", infer_schema_length=50_000)
    cut = int(te.ev_ts.min())
    dev_end = cut - 2 * DAY
    res = dict(data=D, cfg=vars(a))

    # ------------------------------------------------------------------ dev: choose w
    trd = tr.subset_events(np.flatnonzero(tr.ev_ts < dev_end))
    A_dev = fit_a(trd, dev_end, a)
    B_dev, tb = fit_b(df, dev_end, vocab, a)
    dev_ev = np.flatnonzero(tr.ev_ts >= dev_end)
    hs = offer.histories_from_rows(tr, dev_ev)
    sl, y = slate_matrix(tr, dev_ev)
    pa = score_a(A_dev, hs, sl)
    zb = score_b(B_dev, add_skips(tr, meta(tr, dev_ev), hs, a.skips), sl)
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    dev_auc = {k: [valid.AUC(y.ravel(), blend(k, pa, zb, w).ravel())() for w in grid] for k in ("logit", "rank")}
    w_star = {k: float(grid[int(np.argmax(v))]) for k, v in dev_auc.items()}
    res["dev"] = dict(n_slates=len(dev_ev), auc_A=dev_auc["logit"][0], auc_B=dev_auc["logit"][-1],
                      w=w_star, auc_at_w={k: float(max(v)) for k, v in dev_auc.items()},
                      curve={k: [round(x, 5) for x in v] for k, v in dev_auc.items()}, b_fit_s=round(tb, 1))
    print("dev:", json.dumps({k: v for k, v in res["dev"].items() if k != "curve"}), flush=True)
    if a.ledger:   # the pre-registration names the rule; the weights are recorded before the test read
        valid.preregister(a.ledger, a.name + " [auc]", settings=dict(w=w_star, **vars(a)), metric="auc",
                          rule="valid.gate PASS (P>=0.85 select AND confirm halves; delta >= 2x noise) on every dataset seed")
        valid.preregister(a.ledger, a.name + " [chosen]", settings=dict(w=w_star, **vars(a)), metric="chosen",
                          rule="valid.gate PASS (P>=0.85 select AND confirm halves; delta >= 2x noise) on every dataset seed")

    # ------------------------------------------------------------------ test: refit on all of train
    As = fit_a(tr, cut, a)
    offer.set_model(As[0])                     # candidates come from bag member 0
    B, tb = fit_b(df, cut, vocab, a)
    ev = np.arange(len(te.ev_ts))
    hs = offer.histories_from_rows(te, ev)
    hsB = add_skips(tr, meta(te, ev), hs, a.skips)
    sl, y = slate_matrix(te, ev)
    users = te.ev_user
    g = np.repeat(users, sl.shape[1])
    pa = score_a(As, hs, sl)
    zb = score_b(B, hsB, sl)
    out = dict(n_users=len(ev), auc_A=valid.AUC(y.ravel(), pa.ravel())(), auc_B=valid.AUC(y.ravel(), zb.ravel())(),
               b_fit_s=round(tb, 1), b_epochs=[len(m.history) for m in B], corr_logit=float(np.corrcoef(logit(pa).ravel(), zb.ravel())[0, 1]))
    for k in ("logit", "rank"):
        w = w_star[k]
        bl = blend(k, pa, zb, w)
        base = logit(pa) if k == "logit" else prank(pa)
        sd, mu = zb.std(), zb.mean()
        nz = valid.noise_cost(y.ravel(), base.ravel(), zb.ravel(), g, weights=(w,) if w > 0 else (0.05,),
                              combine=(lambda b_, c_, w_: (1 - w_) * b_ + w_ * (c_ * sd + mu)) if k == "logit"
                              else (lambda b_, c_, w_: (1 - w_) * b_ + w_ * prank(c_)))
        noise = float(nz["loss_by_weight"].get(w, 0.0)) if w > 0 else 0.0
        v = valid.gate(y.ravel(), base.ravel(), bl.ravel(), g, metric="auc", noise=max(noise, 0.0),
                       ledger=a.ledger, name=a.name + " [auc]", rerun=k == "rank")
        out[f"{k}_auc"] = dict(w=w, auc=valid.AUC(y.ravel(), bl.ravel())(), noise=noise, verdict=v["verdict"],
                               summary=v["summary"], ci90=v["full"]["ci90"], delta=v["full"]["delta"])
        print(f"test {k}: {v['summary']}", flush=True)

    # ------------------------------------------------------------------ listener: single-offer chosen rate
    if not os.path.exists(f"{D}/truth.npz"):
        print("no truth.npz: chosen-rate listener skipped (AUC only)", flush=True)
        out["chosen"] = None
    else:
        _listener(a, D, L, users, hs, hsB, As, B, w_star, out)
    res["test"] = out
    res["total_s"] = round(time.time() - T0, 1)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
