#!/usr/bin/env python3
"""R141 (box3): the REAL RecSim NG (recsim_ng 0.1.2, interest-evolution app) as a data generator in our shape.
RecSim NG entities used verbatim: corpus.CorpusWithTopicAndQuality (topic one-hot + N(0, 0.7) doc features, topic-dependent quality),
user.InterestEvolutionUser (affinity = -euclidean(interest, doc), MultinomialLogitChoiceModel with a no_click_mass outside option,
interest drift toward the chosen doc by step x doc quality, noise). REPLACED: RecSim's learning CollabFiltering recommender, by our
exposure sampler (our slates are not policy-chosen): each slot is popularity (Zipf over docs), taste (best of TASTEK random docs by
affinity to the CURRENT interest) or uniform random, with shares PMIX. Activity: user u is active at a step with prob p_u
(lognormal around ~12.6 events / 7 days); warm-up = WSTEPS steps before T0 whose clicks only enter histories (no slate logged).
Writes a train.npz in our format (r_ev, r_user, r_item, r_click, e_user, e_ts, e_tb, e_dt, h_off, h_item, h_ts; history = last 20
clicks before the event, ts ascending). Env knobs: NCM (no_click_mass), STEP (interest_step_size), NOISE (interest noise),
QSCALE (x doc quality), PMIX (pop,taste,rand), TASTEK, NUSERS, NDOCS, STEPS, WSTEPS, SEED, OUT.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/work/r141")
import gymfix  # noqa: F401  (gym 0.26 Box shape fix for recsim_ng)
import numpy as np
import tensorflow as tf
from recsim_ng.applications.recsys_partially_observable_rl import corpus as Cp
from recsim_ng.applications.recsys_partially_observable_rl import user as Uu
from recsim_ng.core import value

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
E = os.environ.get
NU, ND, S, WS = int(E("NUSERS", 54456)), int(E("NDOCS", 50000)), int(E("STEPS", 28)), int(E("WSTEPS", 24))
NCM, STEP, QS = float(E("NCM", 1.0)), float(E("STEP", 0.1)), float(E("QSCALE", 1.0))
NOISE = float(E("NOISE", 0)) or None; TK = int(E("TASTEK", 50)); PM = np.array([float(x) for x in E("PMIX", "0.4,0.3,0.3").split(",")])
SEED = int(E("SEED", 0)); tf.random.set_seed(SEED); rng = np.random.default_rng(SEED)
T0, DAY = 1737331200, 86400
cfg = dict(num_users=NU, num_topics=8, num_docs=ND, slate_size=10, history_length=20)
user = Uu.InterestEvolutionUser(cfg, no_click_mass=NCM, interest_step_size=STEP, interest_update_noise_scale=NOISE)
st = user.initial_state()
C = Cp.CorpusWithTopicAndQuality(cfg).initial_state()
F = C.get("doc_features"); Q = C.get("doc_quality") * QS; L = C.get("doc_length")
pop = 1.0 / np.arange(1, ND + 1) ** 0.9; pop = rng.permutation(pop); pop /= pop.sum()
act = np.clip(rng.lognormal(np.log(12.6 / S) - 0.5, 1.0, NU), 0.01, 1.0)
wact = np.clip(rng.lognormal(np.log(10.7 / WS) - 0.5, 1.0, NU), 0.0, 1.0)
say(f"users {NU}, docs {ND}, steps {S} (+{WS} warm-up), NCM {NCM}, STEP {STEP}, NOISE {NOISE}, QSCALE {QS}, PMIX {PM}, TASTEK {TK}")


def slates(interest):
    src = rng.choice(3, size=(NU, 10), p=PM / PM.sum())
    idx = rng.choice(ND, size=(NU, 10), p=pop)                                      # popularity slots
    rnd = rng.integers(0, ND, size=(NU, 10)); idx = np.where(src == 2, rnd, idx)
    cand = rng.integers(0, ND, size=(NU, TK))                                      # taste slots: best of TK random docs
    d = -tf.norm(tf.gather(F, cand) - interest[:, None, :], axis=-1).numpy()
    best = cand[np.arange(NU)[:, None], np.argsort(-d, 1)[:, :10]]
    idx = np.where(src == 1, best, idx)
    for k in range(3):                                                             # no duplicate items within a slate
        dup = np.zeros_like(idx, bool)
        for j in range(1, 10): dup[:, j] = (idx[:, :j] == idx[:, j:j + 1]).any(1)
        if not dup.any(): break
        idx[dup] = rng.integers(0, ND, dup.sum())
    return idx


hist = [[] for _ in range(NU)]                                                     # (ts, item) clicks so far
ev_user, ev_ts, sl, ck = [], [], [], []
for t in range(-WS, S):
    on = rng.random(NU) < (wact if t < 0 else act)
    interest = st.get("interest.state")
    idx = slates(interest.numpy()); it = tf.constant(idx, tf.int32)
    sd = value.Value(doc_features=tf.gather(F, it), doc_quality=tf.gather(Q, it), doc_length=tf.gather(L, it), doc_id=it)
    r = user.next_response(st, sd); ch = r.get("choice").numpy()
    st2 = user.next_state(st, r, sd)
    m = tf.constant(on)[:, None]
    st = value.Value(**{k: tf.where(m if len(v.shape) == 2 else tf.constant(on), v, st.as_dict[k]) for k, v in st2.as_dict.items()})
    base = T0 + t * (7 * DAY // S); ts = base + rng.integers(0, 7 * DAY // S, NU)
    for u in np.flatnonzero(on):
        c = int(ch[u])
        if t >= 0:
            ev_user.append(u); ev_ts.append(int(ts[u])); sl.append(idx[u]); y = np.zeros(10, np.int8)
            if c < 10: y[c] = 1
            ck.append(y)
        if c < 10: hist[u].append((int(ts[u]), int(idx[u, c])))
    if t % 7 == 0 or t == S - 1: say(f"step {t}: active {on.sum()}, click rate {(ch[on] < 10).mean():.3f}")
# assemble train.npz (events in time order; history = clicks strictly before the event, last 20)
ev_user = np.array(ev_user); ev_ts = np.array(ev_ts); o = np.argsort(ev_ts, kind="stable")
ev_user, ev_ts = ev_user[o], ev_ts[o]; sl = np.array(sl)[o]; ck = np.array(ck)[o]; nE = len(ev_user)
hoff = [0]; hit, hts = [], []
H = {u: sorted(h) for u, h in enumerate(hist) if h}
for u, ts in zip(ev_user, ev_ts):
    h = [x for x in H.get(u, []) if x[0] < ts][-20:]
    hit += [x[1] for x in h]; hts += [x[0] for x in h]; hoff.append(len(hit))
np.savez(E("OUT"), r_ev=np.repeat(np.arange(nE), 10), r_user=np.repeat(ev_user, 10), r_item=sl.ravel(), r_click=ck.ravel(),
         e_user=ev_user, e_ts=ev_ts, e_tb=((ev_ts % DAY) // 3600) // 6, e_dt=np.zeros(nE, np.int8),
         h_off=np.array(hoff), h_item=np.array(hit, np.int64), h_ts=np.array(hts, np.int64))
say(f"wrote {E('OUT')}: {nE:,} events, has-click {ck.any(1).mean():.4f}, warm-up+window clicks {sum(len(h) for h in hist):,}")
