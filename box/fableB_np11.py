#!/usr/bin/env python3
"""fable-B NP11: amortised-posterior SET NETWORK over the user's RAW pre-cut evidence, 11-way likelihood incl. the no-click option
(pre-registered box/MESSAGES.md 13:10 UTC 4 Nov). No cache / GBDT columns, no free ids: item vectors V are FIXED to the production
sphfit_c{CUT}_k24_r25gb1 (fit < CUT) at every cut.
Per target event (user u, time t, frame cut C, evidence strictly < C):
  evidence tokens  = the user's last MAXEV events with ts < C: each of its 10 slate items as a token [V_C(item), clicked, skipped,
                     event-no-click, hist=0, (age slot = 0: evidence age from the cut drifts with the cut, oldboy 12:58), log1p item clicks / exposures < C] + the row's own history
                     clicks with h_ts < C (<= 20, warm-ups and in-window) as click tokens (hist=1); a learned null token is always present.
  candidate tokens = [V_C(cand), log1p item clicks / exposures < C, repeat-in-history flag, log1p repeat count]
  event features   = log1p n pre-cut events / clicks, has-click rate (shrunk), log1p hist len, log1p hours from the last history click
                     to the frame CUT (cut-relative, mia 12:54; no target-time or hours-since-cut terms: eval delays are out of val support), time bucket one-hot, day type
  model            = 2-layer self-attention over the tokens -> user state h_u (masked mean + max); per candidate: cross-attention over
                     the tokens + 4 explicit Rocchio scalars (mean / max cos to clicked tokens, mean cos to skipped, sum cos clicked / sqrt n)
                     -> utility u_c; no-click utility u_0 = MLP(h_u, event feats, mean / max candidate hidden); loss = 11-way CE.
Frames (house 3-cut recipe): MODE=va  cuts C1..C3 -> score the pool va rows (ROWS=adx/pool_rg/pool_r6_rg.npz) with V_C4, evidence < C4
                             MODE=d6  cuts C3..C5 -> score ROWS=box5_d6_rows.npy (md5 dec258b6) with V_C6 (train < C6)
                             MODE=ev  cuts C4..C6 -> score eval.npz rows with V_C7
Training frames per cut Ck: first event per user in [Ck, Cscore) UNION all events in [Ck, Ck+1) (FRAMES=first for first only).
EPOCHS fixed (6), LAST epoch scored (val AUC per epoch printed for information only), seeds rank-averaged downstream.
  MODE=va SEED=0 NT=24 VPAT=box/work/vec/sphfit_c{CUT}_k24_r25gb1.npy ROWS=adx/pool_rg/pool_r6_rg.npz OUT=box/work/fableB python box/fableB_np11.py
Output: OUT/fableB_np11_{MODE}_s{SEED}.npy = 11-way probability of the row's candidate, in ROWS order (ev: eval.npz row order),
        + OUT/fableB_np11_{MODE}_rows.npy (the rows) and a json with the per-epoch val AUCs.
"""
import hashlib, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = os.environ.get("MODE", "va"); SEED = int(os.environ.get("SEED", 0)); NT = int(os.environ.get("NT", 8))
EPOCHS = int(os.environ.get("EPOCHS", 6)); BS = int(os.environ.get("BS", 256)); D = int(os.environ.get("D", 64)); MAXEV = int(os.environ.get("MAXEV", 16))
LR = float(os.environ.get("LR", 2e-3)); WD = float(os.environ.get("WD", 1e-4)); DROP = float(os.environ.get("DROP", 0.1)); SUB = float(os.environ.get("SUB", 1.0))
FRAMES = os.environ.get("FRAMES", "both"); DATA = os.environ.get("DATA", "data"); VPAT = os.environ["VPAT"]; OUT = os.environ.get("OUT", "box/work/fableB")
ROWS = os.environ.get("ROWS", ""); YROWS = os.environ.get("YROWS", ""); os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(NT); torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
T0, DAY, NU, NI, HW = 1737331200, 86400, 54456, 50000, 20
SCUT_DAY, TR_DAYS = {"va": (4, [1, 2, 3]), "d6": (6, [3, 4, 5]), "ev": (7, [4, 5, 6])}[MODE]
CUTS = [T0 + d * DAY for d in TR_DAYS] + [T0 + SCUT_DAY * DAY]; CS = CUTS[-1]; NC = len(CUTS)
NAME = f"fableB_np11_{MODE}_s{SEED}"

# ---------------------------------------------------------------- data
T = dict(np.load(f"{DATA}/train.npz")); o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10).astype(np.int32); yev = T["r_click"][o].reshape(-1, 10).astype(np.int8)
slot_of_row = np.empty(len(o), np.int8); slot_of_row[o] = (np.arange(len(o)) % 10).astype(np.int8)
ets = T["e_ts"].astype(np.int64); eu = T["e_user"].astype(np.int64); NE = len(ets)
ysum = yev.sum(1); ylab = np.where(ysum > 0, yev.argmax(1), 10).astype(np.int64)
assert (T["e_user"][T["r_ev"]] == T["r_user"]).all() and ets.max() < CUTS[-1] + 10 * DAY
h_off, h_item, h_ts = T["h_off"], T["h_item"].astype(np.int32), T["h_ts"].astype(np.int64)
# user x time order of all train events (evidence lookups): key = user * 2^32 + ts
order_u = np.lexsort((ets, eu)); key_s = eu[order_u] * (1 << 32) + ets[order_u]
hasclick_s = (ysum[order_u] > 0).astype(np.int64); csum_click = np.concatenate([[0], np.cumsum(hasclick_s)])
uoff = np.searchsorted(key_s, np.arange(NU + 1, dtype=np.int64) * (1 << 32))
# per-cut tables: item vectors + item clicks / exposures < cut (row NI = padding)
Vtab = np.zeros((NC, NI + 1, 8), np.float32); POP = np.zeros((NC, NI + 1, 2), np.float32)
for ci, C in enumerate(CUTS):
    V = np.load(VPAT.replace("{CUT}", str(C))).astype(np.float32); assert V.shape == (NI, 8), V.shape
    Vtab[ci, :NI] = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    m = ets < C; it = cand[m].ravel(); POP[ci, :NI, 0] = np.log1p(np.bincount(it, weights=yev[m].ravel(), minlength=NI)); POP[ci, :NI, 1] = np.log1p(np.bincount(it, minlength=NI))
    say(f"cut {ci} = day {(C - T0) // DAY}: V {os.path.basename(VPAT.replace('{CUT}', str(C)))}, events < cut {m.sum():,}")


def build(tg, ci, C, tts, hist, cands):
    """tg: target train-event ids (or -1 for eval events); ci: cut index; tts: target timestamps; hist: (items, ts) ragged lists via
    offsets; cands: (n, 10) candidate items. Returns a dict of padded numpy arrays."""
    n = len(tg); users = hist["user"]
    lo = uoff[users]; hi = np.searchsorted(key_s, users * (1 << 32) + C)                       # user's events with ts < C: [lo, hi)
    npre = hi - lo; nclk = csum_click[hi] - csum_click[lo]
    k = np.arange(MAXEV); idx = hi[:, None] - 1 - k[None, :]; valid = k[None, :] < npre[:, None]; idx = np.where(valid, idx, 0)
    evi = order_u[idx]; items = np.where(valid[:, :, None], cand[evi], NI).astype(np.int32)                 # (n, MAXEV, 10)
    clicked = np.where(valid[:, :, None], yev[evi], 0).astype(np.int8); nocl = np.where(valid, ysum[evi] == 0, 0).astype(np.int8)
    ev_days = np.zeros(valid.shape, np.float32)   # oldboy 12:58: evidence AGE from the cut is always beyond the training range at the score cut (static taste: age carries no signal) -> dropped (zeros)
    # the target row's own history clicks before the cut (h_ts < C): warm-ups + in-window
    hw_items = np.full((n, HW), NI, np.int32); hw_days = np.zeros((n, HW), np.float32); rep = np.zeros((n, 10), np.float32); hlen = np.zeros(n, np.float32); last = np.zeros(n, np.float32)
    ho, hi_, ht = hist["off"], hist["item"], hist["ts"]
    for r in range(n):
        a, b = ho[r], ho[r + 1]; its = hi_[a:b]; tss = ht[a:b]; hlen[r] = b - a
        if b > a:
            last[r] = np.log1p(max(C - tss[-1], 0) / 3600.0); rep[r] = np.isin(cands[r], its).astype(np.float32) * np.log1p(np.array([(its == c).sum() for c in cands[r]]))
            w = tss < C; its = its[w][-HW:]; tss = tss[w][-HW:]     # all history clicks before the frame cut (44 % of history entries are in-window clicks; declared 13:0x)
            if len(its): hw_items[r, -len(its):] = its                                     # hw_days stays 0 (same drift argument as ev_days)
    tb = np.zeros((n, 4), np.float32); tb[np.arange(n), hist["tb"]] = 1
    evf = np.column_stack([np.log1p(npre), np.log1p(nclk), (nclk + 0.5) / (npre + 1.0), np.log1p(hlen), last, (hlen > 0), tb, hist["dt"]]).astype(np.float32)   # no hours-since-cut: eval's delay mix (up to 7 d) is outside val's support (mia 12:54 / vincent 12:33)
    return dict(items=items.reshape(n, -1), clicked=clicked.reshape(n, -1), nocl=nocl, ev_days=ev_days, hw_items=hw_items, hw_days=hw_days,
                cands=cands.astype(np.int32), rep=rep, evf=evf, ci=np.full(n, ci, np.int8))


def hist_train(evs):
    return dict(user=eu[evs], off=np.concatenate([[0], np.cumsum(h_off[evs + 1] - h_off[evs])]),
                item=np.concatenate([h_item[h_off[e]:h_off[e + 1]] for e in evs]) if len(evs) else np.zeros(0, np.int32),
                ts=np.concatenate([h_ts[h_off[e]:h_off[e + 1]] for e in evs]) if len(evs) else np.zeros(0, np.int64), tb=T["e_tb"][evs].astype(np.int64), dt=T["e_dt"][evs].astype(np.float32))


def first_events(c0, c1):
    m = np.flatnonzero((ets >= c0) & (ets < c1)); _, f = np.unique(eu[m], return_index=True); return m[f]   # events are in time order (convert.py)


# ---- training frames
parts, ys = [], []
for ci, C in enumerate(CUTS[:-1]):
    evs = first_events(C, CS)
    if FRAMES == "both": evs = np.union1d(evs, np.flatnonzero((ets >= C) & (ets < C + DAY)))
    if SUB < 1: evs = rng.choice(evs, int(len(evs) * SUB), replace=False)
    evs = np.sort(evs); parts.append(build(evs, ci, C, ets[evs], hist_train(evs), cand[evs])); ys.append(ylab[evs])
    say(f"train frame cut day {(C - T0) // DAY}: {len(evs):,} events, no-click share {(ylab[evs] == 10).mean():.3f}")
TR = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}; YTR = np.concatenate(ys); NTR = len(YTR); del parts
# ---- score frame
if MODE == "ev":
    E = dict(np.load(f"{DATA}/eval.npz")); oe = np.argsort(E["r_ev"], kind="stable"); cand_e = E["r_item"][oe].reshape(-1, 10).astype(np.int32)
    slot_e = np.empty(len(oe), np.int8); slot_e[oe] = (np.arange(len(oe)) % 10).astype(np.int8); nev_e = len(E["e_ts"])
    assert (E["e_ts"] >= CS).all() and len(np.unique(E["e_user"])) == nev_e
    he = dict(user=E["e_user"].astype(np.int64), off=E["h_off"], item=E["h_item"].astype(np.int32), ts=E["h_ts"].astype(np.int64), tb=E["e_tb"].astype(np.int64), dt=E["e_dt"].astype(np.float32))
    SC = build(np.full(nev_e, -1), NC - 1, CS, E["e_ts"].astype(np.int64), he, cand_e); YSC = None
    row_ev, row_slot = E["r_ev"].astype(np.int64), slot_e; rows_out = np.arange(len(oe))
else:
    rows = np.load(ROWS)["va_rowidx"] if ROWS.endswith(".npz") else np.load(ROWS); rows = rows.astype(np.int64)
    if MODE == "d6": assert hashlib.md5(open(ROWS, "rb").read()).hexdigest()[:8] == "dec258b6", "d6 rows file != box5_d6_rows"
    r_ev = T["r_ev"][rows].astype(np.int64); evs, inv = np.unique(r_ev, return_inverse=True)
    assert (ets[evs] >= CS).all(), "score events must be at/after the score cut"
    SC = build(evs, NC - 1, CS, ets[evs], hist_train(evs), cand[evs]); YSC = T["r_click"][rows].astype(int)
    if YROWS: assert np.array_equal(YSC, np.load(YROWS).astype(int)), "labels != YROWS"
    row_ev, row_slot = inv, slot_of_row[rows]; rows_out = rows
say(f"train events {NTR:,} (tokens/event {1 + MAXEV * 10 + HW}), score events {len(SC['ci']):,}, score rows {len(rows_out):,}")

# ---------------------------------------------------------------- model
Vt = torch.from_numpy(Vtab); POPt = torch.from_numpy(POP)
NTOK = 1 + MAXEV * 10 + HW


def batch(S, b):
    ci = torch.from_numpy(S["ci"][b].astype(np.int64)); items = torch.from_numpy(S["items"][b].astype(np.int64)); hw = torch.from_numpy(S["hw_items"][b].astype(np.int64))
    cl = torch.from_numpy(S["clicked"][b]).float(); nocl = torch.from_numpy(S["nocl"][b]).float().repeat_interleave(10, 1); evd = torch.from_numpy(S["ev_days"][b]).repeat_interleave(10, 1)
    B = len(b); tok_items = torch.cat([torch.full((B, 1), NI), items, hw], 1)                       # (B, NTOK)
    valid = tok_items < NI; valid[:, 0] = True
    hwv = (hw < NI).float(); z = torch.zeros(B, 1)
    f_cl = torch.cat([z, cl, hwv], 1); f_sk = torch.cat([z, (items < NI).float() * (1 - cl), torch.zeros(B, HW)], 1)
    f_nc = torch.cat([z, nocl, torch.zeros(B, HW)], 1); f_wu = torch.cat([z, torch.zeros(B, MAXEV * 10), hwv], 1)
    f_dy = torch.cat([z, evd, torch.from_numpy(S["hw_days"][b])], 1); f_null = torch.cat([torch.ones(B, 1), torch.zeros(B, NTOK - 1)], 1)
    cix = ci[:, None].expand(-1, NTOK); Vtok = Vt[cix, tok_items]; Ptok = POPt[cix, tok_items]
    X = torch.cat([Vtok, torch.stack([f_cl, f_sk, f_nc, f_wu, f_dy, f_null], 2), Ptok], 2)        # (B, NTOK, 16)
    cands = torch.from_numpy(S["cands"][b].astype(np.int64)); cix10 = ci[:, None].expand(-1, 10); Vc = Vt[cix10, cands]
    Q = torch.cat([Vc, POPt[cix10, cands], torch.from_numpy(S["rep"][b])[:, :, None], (torch.from_numpy(S["rep"][b]) > 0).float()[:, :, None]], 2)   # (B, 10, 12)
    return X, valid, Vtok, f_cl, f_sk, Q, Vc, torch.from_numpy(S["evf"][b])


class NP11(nn.Module):
    def __init__(s):
        super().__init__()
        s.tok_in = nn.Linear(16, D); s.cand_in = nn.Linear(12, D); s.ev_in = nn.Linear(11, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2 * D, DROP, batch_first=True, norm_first=True), 2)
        s.pool = nn.Linear(2 * D, D); s.xatt = nn.MultiheadAttention(D, 4, dropout=DROP, batch_first=True)
        s.head_c = nn.Sequential(nn.Linear(4 * D + 4, D), nn.GELU(), nn.Dropout(DROP), nn.Linear(D, 1))
        s.head_0 = nn.Sequential(nn.Linear(4 * D, D), nn.GELU(), nn.Dropout(DROP), nn.Linear(D, 1))

    def forward(s, X, valid, Vtok, f_cl, f_sk, Q, Vc, evf):
        H = s.enc(s.tok_in(X), src_key_padding_mask=~valid)                                        # (B, L, D)
        vm = valid[:, :, None].float(); hmean = (H * vm).sum(1) / vm.sum(1); hmax = H.masked_fill(~valid[:, :, None], -1e4).max(1).values
        hu = s.pool(torch.cat([hmean, hmax], 1))                                                   # (B, D)
        q = s.cand_in(Q); e, _ = s.xatt(q, H, H, key_padding_mask=~valid)                          # (B, 10, D)
        cos = torch.einsum("bcd,bld->bcl", Vc, Vtok)                                               # raw 8-D cosines, (B, 10, L)
        wc = (f_cl * valid.float())[:, None, :]; ws = (f_sk * valid.float())[:, None, :]; nc = wc.sum(2); ns = ws.sum(2)
        roc = torch.stack([(cos * wc).sum(2) / nc.clamp(min=1), (cos * ws).sum(2) / ns.clamp(min=1),
                           (cos * wc - 2 * (1 - wc)).max(2).values * (nc > 0), (cos * wc).sum(2) / nc.clamp(min=1).sqrt()], 2)   # (B, 10, 4)
        hub = hu[:, None, :].expand(-1, 10, -1); zc = torch.cat([q, e, hub, q * e, roc], 2)
        uc = s.head_c(zc).squeeze(2)                                                              # (B, 10)
        hc = q + e; u0 = s.head_0(torch.cat([hu, s.ev_in(evf), hc.mean(1), hc.max(1).values], 1))  # (B, 1)
        return torch.cat([uc, u0], 1)


def score(model, S):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(S["ci"]), 2048): out.append(F.softmax(model(*batch(S, np.arange(i, min(i + 2048, len(S["ci"]))))), 1)[:, :10].numpy())
    model.train(); return np.concatenate(out)


model = NP11(); npar = sum(p.numel() for p in model.parameters()); say(f"NP11 params {npar:,}; D {D}, MAXEV {MAXEV}, NTOK {NTOK}, BS {BS}, EPOCHS {EPOCHS}, lr {LR}, threads {NT}")
steps = EPOCHS * ((NTR + BS - 1) // BS); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.15)
Yt = torch.from_numpy(YTR); log = {"epochs": []}
for ep in range(EPOCHS):
    perm = rng.permutation(NTR); tot, nb = 0.0, 0
    for i in range(0, NTR, BS):
        b = perm[i:i + BS]; logits = model(*batch(TR, b)); loss = F.cross_entropy(logits, Yt[b])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item(); nb += 1
        if nb % 200 == 0: say(f"ep {ep} batch {nb}/{(NTR + BS - 1) // BS} loss {tot / nb:.4f}")
    P10 = score(model, SC); prow = P10[row_ev, row_slot]
    auc = roc_auc_score(YSC, prow) if YSC is not None else float("nan")
    log["epochs"].append(dict(ep=ep, loss=tot / nb, auc=auc)); say(f"EPOCH {ep}: train loss {tot / nb:.4f}; score-frame global AUC {auc:.5f} (information only; LAST epoch is the member)")
assert np.isfinite(prow).all() and len(prow) == len(rows_out)
np.save(f"{OUT}/{NAME}.npy", prow.astype(np.float32)); np.save(f"{OUT}/fableB_np11_{MODE}_rows.npy", rows_out)
json.dump(dict(name=NAME, mode=MODE, seed=SEED, params=npar, epochs=EPOCHS, cuts=CUTS, frames=FRAMES, n_train_events=NTR, log=log), open(f"{OUT}/{NAME}.json", "w"), indent=1)
say(f"DONE {NAME}: {len(prow):,} rows -> {OUT}/{NAME}.npy; final AUC {auc:.5f}")
