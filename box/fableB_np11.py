#!/usr/bin/env python3
"""marla (fable-B) NP11: amortised-posterior SET NETWORK over the user's RAW pre-cut evidence, 11-way likelihood incl. the no-click option
(pre-registered box/MESSAGES.md 12:40 UTC 4 Nov, drift fixes 13:05 / 13:12, R172 pretraining 13:05). No cache / GBDT columns, no free ids:
item vectors V are FIXED to the production sphfit_c{CUT}_k24_r25gb1 (fit < CUT) at every cut.
Per target event (user u, frame cut C, evidence strictly < C):
  evidence tokens  = the user's last MAXEV events with ts < C: each of its 10 slate items as a token [V_C(item), clicked, skipped,
                     event-no-click, hist=0, (age slot = 0: evidence age from the cut drifts with the cut, oldboy 12:58), log1p item
                     clicks / exposures < C] + the row's own history clicks with h_ts < C (<= 20) as click tokens (hist=1);
                     a learned null token is always present.
  candidate tokens = [V_C(cand), log1p item clicks / exposures < C, repeat-in-history flag, log1p repeat count]
                     V2=1 adds 4 sufficient statistics of the FULL pre-cut evidence: cos(cand, unit sum of V over ALL the user's clicked items
                     < C incl. warm-ups) + log1p count, and the same over ALL skipped items < C (the last-MAXEV window loses heavy users' evidence)
  event features   = log1p n pre-cut events / clicks, has-click rate (shrunk), log1p hist len, log1p hours from the last history click
                     to the frame CUT (cut-relative, mia 12:54; no target-time / hours-since-cut terms: eval delays are out of val
                     support), time bucket one-hot, day type
  model            = 2-layer self-attention over the tokens -> user state h_u (masked mean + max); per candidate: cross-attention over
                     the tokens + 4 explicit Rocchio scalars (mean / max cos to clicked tokens, mean cos to skipped, sum cos clicked / sqrt n)
                     -> utility u_c; no-click utility u_0 = MLP(h_u, event feats, mean / max candidate hidden); loss = 11-way CE.
Frames (house 3-cut recipe): MODE=va  cuts C1..C3 -> score the pool va rows (ROWS=adx/pool_rg/pool_r6_rg.npz) with V_C4, evidence < C4
                             MODE=d6  cuts C3..C5 -> score ROWS=box5_d6_rows.npy (md5 dec258b6) with V_C6 (train < C6)
                             MODE=ev  cuts C4..C6 -> score eval.npz rows with V_C7
Training frames per cut Ck: first event per user in [Ck, Cscore) (FRAMES=first) UNION all events in [Ck, Ck+1) (FRAMES=both).
EPOCHS fixed, LAST epoch scored (val AUC per epoch printed for information only), seeds rank-averaged downstream.
R172 SYNTHETIC PRETRAINING (PRETRAIN=dir1,dir2,...; each dir = osprey's box/work/r172/c{d}_s{seed}: train.npz from box6_r172_fmt.py +
r6_twin3.json, or twin.npz + truth.npz; generated with TWIN_CUT = this leg's score cut; item vectors TWVEC = sphfit_c{CUT}_k24_r172.npy at the leg cut): the same frames are built from each twin (events = the real users / timestamps < CUT with the twin's
slates C and clicks y; histories = the twin's own clicks cl_u / cl_i / cl_t before the event, last 20; item vectors = truth.npz Vhat
(truth degraded to cos 0.833, the twin's estimator stand-in) at every cut; pop tables from the twin's own events), the net is trained
EPOCHS_PRE epochs on them (own OneCycle), the pretrained net is scored on the real score frame (diagnostic *_pre.npy), then fine-tuned
on the real frames with EXACTLY the control's schedule (EPOCHS, same seed). Control = the same run without PRETRAIN.
  MODE=va SEED=0 NT=24 VPAT=box/work/vec/sphfit_c{CUT}_k24_r25gb1.npy ROWS=adx/pool_rg/pool_r6_rg.npz OUT=box/work/fableB python box/fableB_np11.py
Output: OUT/{TAG}_{MODE}_s{SEED}.npy (TAG default fableB_np11) = 11-way probability of the row's candidate, in ROWS order (ev: eval.npz
row order), + OUT/{TAG}_{MODE}_rows.npy and a json with the per-epoch AUCs.
"""
import hashlib, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = os.environ.get("MODE", "va"); SEED = int(os.environ.get("SEED", 0)); NT = int(os.environ.get("NT", 8))
EPOCHS = int(os.environ.get("EPOCHS", 4)); BS = int(os.environ.get("BS", 256)); D = int(os.environ.get("D", 64)); MAXEV = int(os.environ.get("MAXEV", 8))
LR = float(os.environ.get("LR", 2e-3)); WD = float(os.environ.get("WD", 1e-4)); DROP = float(os.environ.get("DROP", 0.1)); SUB = float(os.environ.get("SUB", 1.0))
FRAMES = os.environ.get("FRAMES", "first"); DATA = os.environ.get("DATA", "data"); VPAT = os.environ["VPAT"]; OUT = os.environ.get("OUT", "box/work/fableB")
ROWS = os.environ.get("ROWS", ""); YROWS = os.environ.get("YROWS", ""); os.makedirs(OUT, exist_ok=True)
PRETRAIN = [d for d in os.environ.get("PRETRAIN", "").split(",") if d]; EPOCHS_PRE = int(os.environ.get("EPOCHS_PRE", 2))
V2 = int(os.environ.get("V2", 0)); TAG = os.environ.get("TAG", "fableB_np11" + ("v2" if V2 else "") + ("pt" if PRETRAIN else ""))   # V2: full-evidence sufficient statistics (pre-registered 14:0x)
torch.set_num_threads(NT); torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
T0, DAY, NU, NI, HW = 1737331200, 86400, 54456, 50000, 20
SCUT_DAY, TR_DAYS = {"va": (4, [1, 2, 3]), "d6": (6, [3, 4, 5]), "ev": (7, [4, 5, 6])}[MODE]
CUTS = [T0 + d * DAY for d in TR_DAYS] + [T0 + SCUT_DAY * DAY]; CS = CUTS[-1]; NC = len(CUTS)
NAME = f"{TAG}_{MODE}_s{SEED}"


class Src:
    """One event source (real train.npz, or a twin) with its per-cut item-vector / popularity tables and the frame builder."""

    def __init__(s, label, cand, yev, eu, ets, h_off, h_item, h_ts, e_tb, e_dt, Vs):
        s.label, s.cand, s.yev, s.eu, s.ets = label, cand, yev, eu.astype(np.int64), ets.astype(np.int64)
        s.h_off, s.h_item, s.h_ts, s.e_tb, s.e_dt = h_off.astype(np.int64), h_item.astype(np.int32), h_ts.astype(np.int64), e_tb.astype(np.int64), e_dt.astype(np.float32)
        s.ysum = yev.sum(1); s.ylab = np.where(s.ysum > 0, yev.argmax(1), 10).astype(np.int64)
        assert len(s.h_off) == len(s.ets) + 1 and (np.diff(s.h_off) >= 0).all()
        s.order_u = np.lexsort((s.ets, s.eu)); s.key_s = s.eu[s.order_u] * (1 << 32) + s.ets[s.order_u]
        s.csum_click = np.concatenate([[0], np.cumsum((s.ysum[s.order_u] > 0).astype(np.int64))])
        s.uoff = np.searchsorted(s.key_s, np.arange(NU + 1, dtype=np.int64) * (1 << 32))
        s.Vtab = np.zeros((NC, NI + 1, 8), np.float32); s.POP = np.zeros((NC, NI + 1, 2), np.float32)
        for ci, C in enumerate(CUTS):
            V = Vs[ci].astype(np.float32); assert V.shape == (NI, 8), V.shape
            s.Vtab[ci, :NI] = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
            m = s.ets < C; it = cand[m].ravel(); s.POP[ci, :NI, 0] = np.log1p(np.bincount(it, weights=yev[m].ravel(), minlength=NI)); s.POP[ci, :NI, 1] = np.log1p(np.bincount(it, minlength=NI))
            say(f"[{label}] cut {ci} = day {(C - T0) // DAY}: events < cut {m.sum():,}")
        if V2:   # user-level sums over ALL pre-cut slate evidence per cut: clicked-item vectors / skipped-item vectors + counts
            s.Ucl = np.zeros((NC, NU, 8), np.float32); s.Usk = np.zeros((NC, NU, 8), np.float32); s.Ncl = np.zeros((NC, NU), np.float32); s.Nsk = np.zeros((NC, NU), np.float32)
            for ci, C in enumerate(CUTS):
                m = s.ets < C; it = cand[m].ravel(); us = np.repeat(s.eu[m], 10); cl = yev[m].ravel().astype(np.float32); Vi = s.Vtab[ci][it]
                for d in range(8):
                    s.Ucl[ci, :, d] = np.bincount(us, weights=Vi[:, d] * cl, minlength=NU); s.Usk[ci, :, d] = np.bincount(us, weights=Vi[:, d] * (1 - cl), minlength=NU)
                s.Ncl[ci] = np.bincount(us, weights=cl, minlength=NU); s.Nsk[ci] = np.bincount(us, weights=1 - cl, minlength=NU)

    def hist(s, evs):
        return dict(user=s.eu[evs], off=np.concatenate([[0], np.cumsum(s.h_off[evs + 1] - s.h_off[evs])]),
                    item=np.concatenate([s.h_item[s.h_off[e]:s.h_off[e + 1]] for e in evs]) if len(evs) else np.zeros(0, np.int32),
                    ts=np.concatenate([s.h_ts[s.h_off[e]:s.h_off[e + 1]] for e in evs]) if len(evs) else np.zeros(0, np.int64), tb=s.e_tb[evs], dt=s.e_dt[evs])

    def first_events(s, c0, c1):
        m = np.flatnonzero((s.ets >= c0) & (s.ets < c1)); o = np.argsort(s.ets[m], kind="stable"); m = m[o]; _, f = np.unique(s.eu[m], return_index=True); return np.sort(m[f])

    def build(s, ci, C, tts, hist, cands):
        """ci: cut index; tts: target timestamps; hist: the targets' histories (ragged); cands: (n, 10). Padded numpy arrays."""
        n = len(tts); users = hist["user"]
        lo = s.uoff[users]; hi = np.searchsorted(s.key_s, users * (1 << 32) + C)                      # the user's events with ts < C: [lo, hi)
        npre = hi - lo; nclk = s.csum_click[hi] - s.csum_click[lo]
        k = np.arange(MAXEV); idx = hi[:, None] - 1 - k[None, :]; valid = k[None, :] < npre[:, None]; idx = np.where(valid, idx, 0)
        evi = s.order_u[idx]; items = np.where(valid[:, :, None], s.cand[evi], NI).astype(np.int32)       # (n, MAXEV, 10)
        clicked = np.where(valid[:, :, None], s.yev[evi], 0).astype(np.int8); nocl = np.where(valid, s.ysum[evi] == 0, 0).astype(np.int8)
        ev_days = np.zeros(valid.shape, np.float32)                                                     # age slot kept at 0 (drift)
        hw_items = np.full((n, HW), NI, np.int32); hw_days = np.zeros((n, HW), np.float32); rep = np.zeros((n, 10), np.float32); hlen = np.zeros(n, np.float32); last = np.zeros(n, np.float32)
        wsum = np.zeros((n, 8), np.float32); wcnt = np.zeros(n, np.float32); Vc_ = s.Vtab[ci]
        ho, hi_, ht = hist["off"], hist["item"], hist["ts"]
        for r in range(n):
            a, b = ho[r], ho[r + 1]; its = hi_[a:b]; tss = ht[a:b]; hlen[r] = b - a
            if b > a:
                last[r] = np.log1p(max(C - tss[-1], 0) / 3600.0); rep[r] = np.isin(cands[r], its).astype(np.float32) * np.log1p(np.array([(its == c).sum() for c in cands[r]]))
                if V2:
                    wu_ = its[tss < T0]; wcnt[r] = len(wu_)                                          # warm-up clicks (not in any slate event)
                    if len(wu_): wsum[r] = Vc_[wu_].sum(0)
                w = tss < C; its = its[w][-HW:]
                if len(its): hw_items[r, -len(its):] = its
        days = (C - T0) / DAY if V2 else 1.0   # mia 14:08 (V2 only; v1 is registered as is): counts as PER-DAY rates so eval's 7-day window is inside the training range
        cf = np.zeros((n, 10, 4), np.float32)
        if V2:   # sufficient statistics of the FULL pre-cut evidence: cos(cand, unit(sum clicked V)), log1p n clicked, same for skipped
            Uc = s.Ucl[ci][users] + wsum; nc_ = s.Ncl[ci][users] + wcnt; Us = s.Usk[ci][users]; ns_ = s.Nsk[ci][users]
            Vcand = Vc_[cands]                                                                       # (n, 10, 8)
            cf[:, :, 0] = np.einsum("ncd,nd->nc", Vcand, Uc / np.maximum(np.linalg.norm(Uc, axis=1, keepdims=True), 1e-9)) * (nc_ > 0)[:, None]
            cf[:, :, 1] = np.log1p(nc_ / days)[:, None]   # per-day rate (mia 14:08)
            cf[:, :, 2] = np.einsum("ncd,nd->nc", Vcand, Us / np.maximum(np.linalg.norm(Us, axis=1, keepdims=True), 1e-9)) * (ns_ > 0)[:, None]
            cf[:, :, 3] = np.log1p(ns_ / days)[:, None]
        tb = np.zeros((n, 4), np.float32); tb[np.arange(n), hist["tb"]] = 1
        evf = np.column_stack([np.log1p(npre / days), np.log1p(nclk / days), (nclk + 0.5) / (npre + 1.0), np.log1p(hlen), last, (hlen > 0), tb, hist["dt"]]).astype(np.float32)
        return dict(items=items.reshape(n, -1), clicked=clicked.reshape(n, -1), nocl=nocl, ev_days=ev_days, hw_items=hw_items, hw_days=hw_days,
                    cands=cands.astype(np.int32), rep=rep, evf=evf, ci=np.full(n, ci, np.int8), cf=cf)

    def train_frames(s):
        parts, ys = [], []
        for ci, C in enumerate(CUTS[:-1]):
            evs = s.first_events(C, CS)
            if FRAMES == "both": evs = np.union1d(evs, np.flatnonzero((s.ets >= C) & (s.ets < C + DAY)))
            if SUB < 1: evs = np.sort(rng.choice(evs, int(len(evs) * SUB), replace=False))
            parts.append(s.build(ci, C, s.ets[evs], s.hist(evs), s.cand[evs])); ys.append(s.ylab[evs])
            say(f"[{s.label}] train frame cut day {(C - T0) // DAY}: {len(evs):,} events, no-click share {(s.ylab[evs] == 10).mean():.3f}")
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, np.concatenate(ys)


def real_source():
    T = dict(np.load(f"{DATA}/train.npz")); o = np.argsort(T["r_ev"], kind="stable")
    cand = T["r_item"][o].reshape(-1, 10).astype(np.int32); yev = T["r_click"][o].reshape(-1, 10).astype(np.int8)
    slot_of_row = np.empty(len(o), np.int8); slot_of_row[o] = (np.arange(len(o)) % 10).astype(np.int8)
    assert (T["e_user"][T["r_ev"]] == T["r_user"]).all()
    Vs = [np.load(VPAT.replace("{CUT}", str(C))) for C in CUTS]; say("real V files: " + ", ".join(os.path.basename(VPAT.replace("{CUT}", str(C))) for C in CUTS))
    return Src("real", cand, yev, T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"], T["e_tb"], T["e_dt"], Vs), T, slot_of_row


TWVEC = os.environ.get("TWVEC", "box/work/vec/sphfit_c{CUT}_k24_r172.npy")   # osprey 13:08: generator true V degraded to cos .833, one file per leg cut


def twin_source(d, real_T):
    """osprey's R172 twin dir. Preferred: {d}/train.npz from box6_r172_fmt.py (real train.npz keys; events = the real users /
    timestamps < TWIN_CUT with the twin's slates / clicks; histories = the twin's own visible last-20 clicks before the event) +
    r6_twin3.json (cut) + the leg's TWVEC vectors at every cut. Fallback: {d}/twin.npz + truth.npz (histories rebuilt from cl_*, Vhat)."""
    jp = f"{d}/r6_twin3.json"; tcut = int(json.load(open(jp))["cut"]) if os.path.exists(jp) else None
    if os.path.exists(f"{d}/train.npz"):
        Z = dict(np.load(f"{d}/train.npz")); n = len(Z["e_ts"]); o = np.argsort(Z["r_ev"], kind="stable")
        cand = Z["r_item"][o].reshape(-1, 10).astype(np.int32); yev = Z["r_click"][o].reshape(-1, 10).astype(np.int8)
        ets = Z["e_ts"].astype(np.int64); eu = Z["e_user"].astype(np.int64)
        tcut = tcut if tcut is not None else CS; assert tcut == CS, f"twin {d} cut {tcut} != this leg's score cut {CS}"
        assert ets[-1] < tcut and np.array_equal(ets, real_T["e_ts"][:n]) and np.array_equal(eu, real_T["e_user"][:n].astype(np.int64)), "twin events != the real prefix < cut"
        assert (len(real_T["e_ts"]) == n or real_T["e_ts"][n] >= tcut) and (np.diff(Z["h_off"]) <= HW).all()
        h_off, h_item, h_ts = Z["h_off"].astype(np.int64), Z["h_item"], Z["h_ts"]; hev_ts = np.repeat(ets, np.diff(h_off)); tie = h_ts >= hev_ts
        nfut = int((h_ts > hev_ts).sum()); assert nfut == 0, f"{nfut} twin history entries AFTER their event (future leak)"   # box5 13:25: counted BEFORE the filter
        if tie.any():   # box5 13:19: box6_r172_fmt.py puts a same-minute EARLIER event's click into the history (h_ts == e_ts, ~1e-4 of entries); drop those entries
            keep = ~tie; L = np.bincount(np.repeat(np.arange(n), np.diff(h_off))[keep], minlength=n); h_off = np.concatenate([[0], np.cumsum(L)]); h_item, h_ts = h_item[keep], h_ts[keep]
            say(f"[twin {d}] dropped {int(tie.sum()):,} history entries with h_ts == their event's ts ({tie.mean():.1e} of entries; 0 were >)")
        assert (h_ts < np.repeat(ets, np.diff(h_off))).all(), "twin histories must be strictly before their event"
        vf = TWVEC.replace("{CUT}", str(CS)); V = np.load(vf).astype(np.float32)
        say(f"[twin {d}] train.npz: {n:,} events < {tcut}, history rows {Z['h_off'][-1]:,} (mean len {np.diff(Z['h_off']).mean():.2f}), click rate {yev.mean():.4f}, vectors {os.path.basename(vf)}")
        return Src(f"twin:{os.path.basename(d.rstrip('/'))}", cand, yev, eu, ets, h_off, h_item, h_ts, Z["e_tb"], Z["e_dt"], [V] * NC)
    Z = np.load(f"{d}/twin.npz"); TR_ = np.load(f"{d}/truth.npz"); prm = json.loads(str(TR_["params"])); tcut = int(prm["cut"])
    assert tcut == CS, f"twin {d} was generated at cut {tcut}, this leg's score cut is {CS}"
    n = len(Z["C"]); ets = real_T["e_ts"].astype(np.int64)[:n]; eu = real_T["e_user"].astype(np.int64)[:n]
    assert (np.diff(ets) >= 0).all() and ets[-1] < tcut and (len(ets) == len(real_T["e_ts"]) or real_T["e_ts"][n] >= tcut), "twin events != the real prefix < cut"
    cu, ci_, ct = Z["cl_u"].astype(np.int64), Z["cl_i"].astype(np.int32), Z["cl_t"].astype(np.int64)
    o = np.lexsort((ct, cu)); cu, ci_, ct = cu[o], ci_[o], ct[o]; ck = cu * (1 << 32) + ct
    hi = np.searchsorted(ck, eu * (1 << 32) + ets); uo = np.searchsorted(ck, eu * (1 << 32)); lo = np.maximum(uo, hi - HW); L = hi - lo
    h_off = np.concatenate([[0], np.cumsum(L)]); idx = np.repeat(lo, L) + (np.arange(h_off[-1]) - np.repeat(h_off[:-1], L))
    Vhat = TR_["Vhat"].astype(np.float32); assert Vhat.shape == (NI, 8)
    say(f"[twin {d}] twin.npz: {n:,} events < {tcut}, {len(ck):,} twin clicks, history rows {h_off[-1]:,} (mean len {L.mean():.2f}), Vhat cos truth {(Vhat * TR_['V']).sum(1).mean():.3f}")
    return Src(f"twin:{os.path.basename(d.rstrip('/'))}", Z["C"].astype(np.int32), Z["y"].astype(np.int8), eu, ets, h_off, ci_[idx], ct[idx],
               real_T["e_tb"][:n], real_T["e_dt"][:n], [Vhat] * NC)


# ---------------------------------------------------------------- data
REAL, T, slot_of_row = real_source()
TR, YTR = REAL.train_frames(); NTR = len(YTR)
if MODE == "ev":
    E = dict(np.load(f"{DATA}/eval.npz")); oe = np.argsort(E["r_ev"], kind="stable"); cand_e = E["r_item"][oe].reshape(-1, 10).astype(np.int32)
    slot_e = np.empty(len(oe), np.int8); slot_e[oe] = (np.arange(len(oe)) % 10).astype(np.int8); nev_e = len(E["e_ts"])
    assert (E["e_ts"] >= CS).all() and len(np.unique(E["e_user"])) == nev_e
    he = dict(user=E["e_user"].astype(np.int64), off=E["h_off"], item=E["h_item"].astype(np.int32), ts=E["h_ts"].astype(np.int64), tb=E["e_tb"].astype(np.int64), dt=E["e_dt"].astype(np.float32))
    SC = REAL.build(NC - 1, CS, E["e_ts"].astype(np.int64), he, cand_e); YSC = None
    row_ev, row_slot = E["r_ev"].astype(np.int64), slot_e; rows_out = np.arange(len(oe))
else:
    rows = np.load(ROWS)["va_rowidx"] if ROWS.endswith(".npz") else np.load(ROWS); rows = rows.astype(np.int64)
    if MODE == "d6": assert hashlib.md5(open(ROWS, "rb").read()).hexdigest()[:8] == "dec258b6", "d6 rows file != box5_d6_rows"
    r_ev = T["r_ev"][rows].astype(np.int64); evs, inv = np.unique(r_ev, return_inverse=True)
    assert (REAL.ets[evs] >= CS).all(), "score events must be at/after the score cut"
    SC = REAL.build(NC - 1, CS, REAL.ets[evs], REAL.hist(evs), REAL.cand[evs]); YSC = T["r_click"][rows].astype(int)
    if YROWS: assert np.array_equal(YSC, np.load(YROWS).astype(int)), "labels != YROWS"
    row_ev, row_slot = inv, slot_of_row[rows]; rows_out = rows
SC["src"] = 0
TWINS = []
if PRETRAIN:
    for d in PRETRAIN: TWINS.append(twin_source(d, T))
    pp = [tw.train_frames() for tw in TWINS]; PT = {k: np.concatenate([p[0][k] for p in pp]) for k in pp[0][0]}; PT["src"] = np.concatenate([np.full(len(p[1]), j + 1, np.int8) for j, p in enumerate(pp)]); YPT = np.concatenate([p[1] for p in pp])
    say(f"pretrain events {len(YPT):,} from {len(TWINS)} twin(s)")
TR["src"] = np.zeros(NTR, np.int8)
say(f"train events {NTR:,} (tokens/event {1 + MAXEV * 10 + HW}), score events {len(SC['ci']):,}, score rows {len(rows_out):,}")

# ---------------------------------------------------------------- model
SRCS = [REAL] + TWINS; Vt = torch.from_numpy(np.stack([s_.Vtab for s_ in SRCS])); POPt = torch.from_numpy(np.stack([s_.POP for s_ in SRCS]))   # (nsrc, NC, NI+1, .)
NTOK = 1 + MAXEV * 10 + HW


def batch(S, b):
    src = torch.from_numpy(np.broadcast_to(np.asarray(S["src"]), (len(S["ci"]),))[b].astype(np.int64)) if np.ndim(S["src"]) else torch.full((len(b),), int(S["src"]))
    ci = torch.from_numpy(S["ci"][b].astype(np.int64)); items = torch.from_numpy(S["items"][b].astype(np.int64)); hw = torch.from_numpy(S["hw_items"][b].astype(np.int64))
    cl = torch.from_numpy(S["clicked"][b]).float(); nocl = torch.from_numpy(S["nocl"][b]).float().repeat_interleave(10, 1); evd = torch.from_numpy(S["ev_days"][b]).repeat_interleave(10, 1)
    B = len(b); tok_items = torch.cat([torch.full((B, 1), NI), items, hw], 1)                       # (B, NTOK)
    valid = tok_items < NI; valid[:, 0] = True
    hwv = (hw < NI).float(); z = torch.zeros(B, 1)
    f_cl = torch.cat([z, cl, hwv], 1); f_sk = torch.cat([z, (items < NI).float() * (1 - cl), torch.zeros(B, HW)], 1)
    f_nc = torch.cat([z, nocl, torch.zeros(B, HW)], 1); f_wu = torch.cat([z, torch.zeros(B, MAXEV * 10), hwv], 1)
    f_dy = torch.cat([z, evd, torch.from_numpy(S["hw_days"][b])], 1); f_null = torch.cat([torch.ones(B, 1), torch.zeros(B, NTOK - 1)], 1)
    sx = src[:, None].expand(-1, NTOK); cix = ci[:, None].expand(-1, NTOK); Vtok = Vt[sx, cix, tok_items]; Ptok = POPt[sx, cix, tok_items]
    X = torch.cat([Vtok, torch.stack([f_cl, f_sk, f_nc, f_wu, f_dy, f_null], 2), Ptok], 2)        # (B, NTOK, 16)
    cands = torch.from_numpy(S["cands"][b].astype(np.int64)); sx10 = src[:, None].expand(-1, 10); cix10 = ci[:, None].expand(-1, 10); Vc = Vt[sx10, cix10, cands]
    rp = torch.from_numpy(S["rep"][b]); Q = torch.cat([Vc, POPt[sx10, cix10, cands], rp[:, :, None], (rp > 0).float()[:, :, None]] + ([torch.from_numpy(S["cf"][b])] if V2 else []), 2)   # (B, 10, 12 [+4 V2])
    return X, valid, Vtok, f_cl, f_sk, Q, Vc, torch.from_numpy(S["evf"][b])


class NP11(nn.Module):
    def __init__(s):
        super().__init__()
        s.tok_in = nn.Linear(16, D); s.cand_in = nn.Linear(12 + 4 * V2, D); s.ev_in = nn.Linear(11, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2 * D, DROP, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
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


def run_epochs(model, S, Y, epochs, tag, log):
    n = len(Y); steps = epochs * ((n + BS - 1) // BS); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.15); Yt = torch.from_numpy(Y); prow = None
    for ep in range(epochs):
        perm = rng.permutation(n); tot, nb = 0.0, 0
        for i in range(0, n, BS):
            b = perm[i:i + BS]; logits = model(*batch(S, b)); loss = F.cross_entropy(logits, Yt[b])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item(); nb += 1
            if nb % 200 == 0: say(f"{tag} ep {ep} batch {nb}/{(n + BS - 1) // BS} loss {tot / nb:.4f}")
        P10 = score(model, SC); prow = P10[row_ev, row_slot]; auc = roc_auc_score(YSC, prow) if YSC is not None else float("nan")
        log.append(dict(stage=tag, ep=ep, loss=tot / nb, auc=auc)); say(f"{tag} EPOCH {ep}: train loss {tot / nb:.4f}; real score-frame global AUC {auc:.5f} (information only; LAST epoch is the member)")
    return prow, auc


model = NP11(); npar = sum(p.numel() for p in model.parameters()); say(f"NP11 params {npar:,}; D {D}, MAXEV {MAXEV}, NTOK {NTOK}, BS {BS}, EPOCHS {EPOCHS}{f' (+ {EPOCHS_PRE} pretrain)' if PRETRAIN else ''}, lr {LR}, threads {NT}")
log = []
if PRETRAIN:
    ppre, apre = run_epochs(model, PT, YPT, EPOCHS_PRE, "PRETRAIN", log); np.save(f"{OUT}/{NAME}_pre.npy", ppre.astype(np.float32))
    say(f"pretrained-only net on the real score frame: AUC {apre:.5f} -> {OUT}/{NAME}_pre.npy (diagnostic)")
prow, auc = run_epochs(model, TR, YTR, EPOCHS, "REAL", log)
assert np.isfinite(prow).all() and len(prow) == len(rows_out)
np.save(f"{OUT}/{NAME}.npy", prow.astype(np.float32)); np.save(f"{OUT}/{TAG}_{MODE}_rows.npy", rows_out)
json.dump(dict(name=NAME, mode=MODE, seed=SEED, params=npar, epochs=EPOCHS, epochs_pre=EPOCHS_PRE if PRETRAIN else 0, pretrain=PRETRAIN, cuts=CUTS, frames=FRAMES,
               n_train_events=NTR, n_pretrain_events=int(len(YPT)) if PRETRAIN else 0, log=log), open(f"{OUT}/{NAME}.json", "w"), indent=1)
say(f"DONE {NAME}: {len(prow):,} rows -> {OUT}/{NAME}.npy; final AUC {auc:.5f}")
