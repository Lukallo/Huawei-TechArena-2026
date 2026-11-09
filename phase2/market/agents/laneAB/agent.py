"""Lane A (GBDT offer scorer) + lane B (SASRec) blend as a market agent. Template: agents/laneA.

Stages (each overwrites OFFERS.csv atomically, so a SIGKILL at the limit keeps the last complete stage):
  0. recent-or-popular (instant);  1. lane A alone (~3-5 s);  2. A+B logit blend (1-W) logit(p_A) + W z_B, with
  SASRec trained on HIST.parquet under a time budget (deadline AB_DEADLINE s after start, default 40).
SASRec input is typed (v2) when AB_SKIPS > 0: the user's shown-not-clicked items from HIST (AB_SKIPS per slate) and
our released offers the user did not take (feedback response 0) enter the encoder as skip events.
Env: TK_REPO (repo root if this folder is copied), AB_W (blend weight), AB_SKIPS, AB_LOSS, AB_DEADLINE, N_THREADS."""
import os, sys, time
t0 = time.time()
import numpy as np, polars as pl
REPO = os.environ.get("TK_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
sys.path[:0] = [REPO, REPO + "/phase2/offer", REPO + "/phase2/market/agents", REPO + "/phase2/sasrec"]
os.environ.setdefault("N_THREADS", "2")
import offer, offerlib as ol
W = float(os.environ.get("AB_W", "0.3"))
SKIPS = int(os.environ.get("AB_SKIPS", "0"))
LOSS = os.environ.get("AB_LOSS", "sampled")
DEADLINE = float(os.environ.get("AB_DEADLINE", "40"))

a = ol.parse_args(); req, hist, fb = ol.load(a)
users = [q["user_id"] for q in req]
ol.write_offers(a.out, users, ol.recent_or_popular(req, hist))
n_items = ol.n_items_of(a, hist, req)
hist = hist.sort(["timestamp", "event_id", "item_id"])
# ---- stage 1: lane A (same as agents/laneA)
ev = hist.group_by("event_id", maintain_order=True).agg(pl.col("user_id").first(), pl.col("timestamp").first())
emap = {e: k for k, e in enumerate(ev["event_id"].to_list())}
ev_user = ev["user_id"].to_numpy(); ev_ts = ev["timestamp"].to_numpy()
clk = {}
cl = hist.filter(pl.col("clicked") == 1)
cmap = dict(zip(cl["event_id"].to_list(), cl["item_id"].to_list()))
hi, ht, ptr = [], [], [0]
for e, u, t in zip(ev["event_id"].to_list(), ev_user, ev_ts):
    h = clk.get(u, [])[-20:]
    hi += [x[0] for x in h]; ht += [x[1] for x in h]; ptr.append(len(hi))
    if e in cmap: clk.setdefault(u, []).append((cmap[e], int(t)))
rows = offer.Rows(np.array([emap[e] for e in hist["event_id"].to_list()]), hist["item_id"].to_numpy(),
                  hist["clicked"].to_numpy().astype(np.int8), ev_user, ev_ts, np.array(ptr), np.array(hi, np.int64),
                  np.array(ht, np.int64), int(max(ev_user.max(), max(users)) + 1), n_items)
m = offer.OfferModel().fit(rows); offer.set_model(m)
hs = [[(i, t, 1) for i, t in zip(q["history_item_ids"], q["history_timestamps"])] for q in req]
cand = offer.candidates(hs, 50); sc = offer.score(hs, cand)
pick = offer.policy(sc, cand)
ol.write_offers(a.out, users, pick)
t_a = time.time() - t0
# ---- stage 2: SASRec + blend
import torch
torch.set_num_threads(int(os.environ["N_THREADS"]))
import sasrec as S
seq = S.build_sequences(hist, maxlen=50, skips=SKIPS, verbose=False)
budget = max(3.0, DEADLINE - (time.time() - t0) - 4.0)
B = S.fit(seq, epochs=30, loss=LOSS, time_budget_s=budget, verbose=False, dev=torch.device("cpu"))
hsB = hs
if SKIPS:
    rng = np.random.default_rng(0)
    neg = {}
    nz = hist.filter(pl.col("clicked") == 0).group_by("event_id", maintain_order=True).agg(
        pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("item_id"))
    for u, t, its in zip(nz["user_id"].to_list(), nz["timestamp"].to_list(), nz["item_id"].to_list()):
        for k in rng.choice(len(its), min(SKIPS, len(its)), replace=False):
            neg.setdefault(u, []).append((int(its[k]), int(t), 0))
    if fb is not None and len(fb):        # our released offers that were not taken = skip events
        own = fb.filter(pl.col("response") == 0)
        for u, i, t in zip(own["user_id"].to_list(), own["item_id"].to_list(), own["timestamp"].to_list()):
            neg.setdefault(u, []).append((int(i), int(t), 0))
    hsB = [h + [x for x in neg.get(q["user_id"], []) if x[1] < q["timestamp"]][-60:] for h, q in zip(hs, req)]
zb = S.score(B, hsB, cand, out="logit")
pa = np.clip(sc, 1e-6, 1 - 1e-6)
z = np.where((cand >= 0) & np.isfinite(zb), (1 - W) * np.log(pa / (1 - pa)) + W * zb, -np.inf)
pick2 = cand[np.arange(len(cand)), np.argmax(z, 1)]
ol.write_offers(a.out, users, pick2)
print(f"laneAB: A {t_a:.1f}s, total {time.time() - t0:.1f}s, SASRec {len(B.history)} epochs, W {W}, skips {SKIPS}, "
      f"picks changed vs A {np.mean(pick2 != pick):.3f}", flush=True)
