#!/usr/bin/env python3
"""SINGLE term inputs (box/single/SINGLE_SPEC.md, box1): per-cut seg / grp / ehc, label-free except ehc (labels strictly < cut).
STAGE cut D  (D = 1..7, cut c = T0 + D days):
  grp_c(i)  = argmax NMF-20 (KL, mu, 150 it, nndsvda, seed 0) components on the pre-c user x item IMPRESSION matrix (rows r_ts < c only)
  km_c      = MiniBatchKMeans(20, seed 0, n_init 3) on users' decayed (HL 1 d) pre-c group impression mix (f5.py construction)
  ehc_c(u)  = logit of the beta-binomial event has-click rate from events < c (a, b by MoM on per-user rates, users with >= 1 event);
              users with no events < c -> 0 (= logit 0.5, per spec)
  -> box/work/single/cut{D}.npz (grp, km centroids, Uc mix, ehc)
STAGE rows PRE (v_ | d6_ | final_): every cache row gets (seg, grp, ehc) of its OWN frame cut: training rows -> the frame's cut (frames rebuilt
  with pipeline.py's rule, TARGETS=all; asserted == box1's K24 {PRE}Rtr), scored rows -> the scoring cut (C4 / C6 / C7).
  seg(u, e) = km_c.predict(normalised(Uc_c[u] + OW * own-slate group counts)), OW 1; users with no pre-c impressions -> 20 (cold).
  -> box/work/single/{PRE}{tr,va|ev}_{seg,grp}.npy (int16), _ehc.npy (float32), + the R arrays used ({PRE}Rtr / Rva / Rev, md5 in log).
  Consumers MUST assert np.array_equal(their cache's R file, the R file shipped here)."""
import os, sys, hashlib
import numpy as np, scipy.sparse as sp
from sklearn.decomposition import NMF
from sklearn.cluster import MiniBatchKMeans
T0, DAY, NU, NI, G, KS = 1737331200, 86400, 54456, 50000, 20, 20; C = lambda d: T0 + d * DAY
O = "box/work/single"; os.makedirs(O, exist_ok=True)
T = np.load("data/train.npz"); ets, eu, r_ev = T["e_ts"], T["e_user"].astype(np.int64), T["r_ev"]; rts = ets[r_ev]
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()[:8]
o = np.argsort(r_ev, kind="stable"); hc_ev = T["r_click"][o].reshape(-1, 10).max(1).astype(float)
def stage_cut(D):
    """tyler 20:49 (3): ONE id space. NMF + k-means are FIT at C1 only; cut D > 1 projects its pre-cut item impression profiles onto the C1
    user factors W (KL multiplicative updates on H with W fixed, 100 it, init = C1 H) -> argmax group; users' mixes at cut D are assigned with
    the C1 centroids. Items with no pre-cut impressions at cut D keep their C1 group (argmax of C1 H; 0 if unseen at C1 too)."""
    c = C(D); pre = rts < c; assert rts[pre].max() < c
    pu, pi = T["r_user"][pre].astype(np.int64), T["r_item"][pre].astype(np.int64); pt = rts[pre]
    M = sp.csr_matrix((np.ones(len(pu), np.float32), (pu, pi)), shape=(NU, NI)); M.sum_duplicates()
    if D == 1:
        nmf = NMF(G, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=150, random_state=0); W = nmf.fit_transform(M); H = nmf.components_
        np.savez(f"{O}/c1_fit.npz", W=W.astype(np.float64), H=H.astype(np.float64))
    else:
        F1 = np.load(f"{O}/c1_fit.npz"); W, H1 = F1["W"], F1["H"]; H = H1.copy() + 1e-9
        Mc = M.tocoo(); r_, c_, x_ = Mc.row, Mc.col, Mc.data.astype(np.float64); Wsum = W.sum(0)[:, None]
        for _ in range(100):
            wh = np.maximum((W[r_] * H[:, c_].T).sum(1), 1e-12)
            num = np.asarray(sp.csr_matrix((x_ / wh, (r_, c_)), shape=(NU, NI)).T @ W).T            # G x NI = W^T (X / WH)
            H *= num / np.maximum(Wsum, 1e-12)
        seen = np.asarray(M.sum(0)).ravel() > 0; H = np.where(seen[None, :], H, H1)
    grp = (H / np.maximum(H.sum(1, keepdims=True), 1e-12)).argmax(0).astype(np.int16)
    Uc = np.asarray(sp.csr_matrix((0.5 ** ((c - pt) / DAY), (pu, grp[pi])), shape=(NU, G)).todense())
    has = Uc.sum(1) > 0
    if D == 1:
        km = MiniBatchKMeans(KS, random_state=0, n_init=3).fit(Uc[has] / Uc[has].sum(1, keepdims=True)); cent_ = km.cluster_centers_
    else:
        cent_ = np.load(f"{O}/cut1.npz")["cent"]
    class _K: cluster_centers_ = cent_
    km = _K()
    pe = ets < c; n = np.bincount(eu[pe], minlength=NU).astype(float); k = np.bincount(eu[pe], hc_ev[pe], minlength=NU)
    r = k[n >= 1] / n[n >= 1]; m, v = r.mean(), r.var(); s = m * (1 - m) / v - 1; a, b = m * s, (1 - m) * s
    p = (k + a) / (n + a + b); ehc = np.where(n >= 1, np.log(p / (1 - p)), 0.0).astype(np.float32)
    np.savez(f"{O}/cut{D}.npz", grp=grp, cent=km.cluster_centers_, Uc=Uc.astype(np.float32), has=has, ehc=ehc, ab=np.array([a, b]))
    print(f"cut D{D}: pre rows {pre.sum():,}, users with impressions {has.sum():,}, MoM a {a:.3f} b {b:.3f}", flush=True)
def first_events(c, end):
    m = np.where((ets >= c) & (ets < end))[0]; _, f = np.unique(eu[m], return_index=True); return m[f]
def rows_of(evs):
    sel = np.zeros(len(ets), bool); sel[evs] = True; rr = np.where(sel[r_ev])[0]; return rr[np.argsort(r_ev[rr], kind="stable")]
def label_rows(D, users, items, events_key, slate_items):
    """seg / grp / ehc for rows (users, items) whose event slates are slate_items[event_key] (10 items per event), at cut D."""
    Z = np.load(f"{O}/cut{D}.npz"); grp, cent, Uc, has, ehc = Z["grp"], Z["cent"], Z["Uc"], Z["has"], Z["ehc"]
    ue, inv = np.unique(events_key, return_inverse=True); eu_ = np.zeros(len(ue), np.int64); eu_[inv] = users
    S = np.zeros((len(ue), G)); np.add.at(S, (inv, grp[items]), 1.0)
    Vv = Uc[eu_] + S; Vv = Vv / Vv.sum(1, keepdims=True)
    seg_e = ((Vv[:, None, :] - cent[None]) ** 2).sum(2).argmin(1).astype(np.int16); seg_e[~has[eu_]] = KS
    return seg_e[inv], grp[items], ehc[users]
def stage_rows(PRE):
    VD, END, NC = {"v_": (4, C(4), 3), "d6_": (6, C(6), 5), "final_": (7, C(7), 6)}[PRE]
    Rtr = np.load(f"box/work/k24/{PRE}Rtr.npy"); segs, fc = [], []
    for d in range(1, NC + 1):
        rr = rows_of(np.union1d(first_events(C(d), END), np.where((ets >= C(d)) & (ets < C(d) + DAY))[0])); segs.append(rr); fc.append(np.full(len(rr), d))
    assert (np.concatenate(segs) == Rtr).all(), f"{PRE} frame reconstruction != Rtr"; fc = np.concatenate(fc)
    out = {k: np.zeros(len(Rtr), dt) for k, dt in (("seg", np.int16), ("grp", np.int16), ("ehc", np.float32))}
    for d in range(1, NC + 1):
        m = fc == d; idx = Rtr[m]; s, g, e = label_rows(d, T["r_user"][idx].astype(np.int64), T["r_item"][idx].astype(np.int64), r_ev[idx], None)
        out["seg"][m], out["grp"][m], out["ehc"][m] = s, g, e
    for k, x in out.items(): np.save(f"{O}/{PRE}tr_{k}.npy", x)
    np.save(f"{O}/{PRE}Rtr.npy", Rtr)
    if PRE == "final_":
        E = np.load("data/eval.npz"); Rev = np.load("box/work/k24/final_Rev.npy"); idx = Rev.astype(np.int64)
        s, g, e = label_rows(7, E["r_user"][idx].astype(np.int64), E["r_item"][idx].astype(np.int64), E["r_ev"][idx], None)
        tag = "ev"; np.save(f"{O}/{PRE}Rev.npy", Rev)
    else:
        Rva = np.load(f"box/work/k24/{PRE}Rva.npy"); idx = Rva.astype(np.int64); assert (rts[idx] >= C(VD)).all()
        s, g, e = label_rows(VD, T["r_user"][idx].astype(np.int64), T["r_item"][idx].astype(np.int64), r_ev[idx], None)
        tag = "va"; np.save(f"{O}/{PRE}Rva.npy", Rva)
    np.save(f"{O}/{PRE}{tag}_seg.npy", s); np.save(f"{O}/{PRE}{tag}_grp.npy", g); np.save(f"{O}/{PRE}{tag}_ehc.npy", e)
    print(f"{PRE}: tr rows {len(Rtr):,} (Rtr md5 {md5(f'{O}/{PRE}Rtr.npy')}), {tag} rows {len(idx):,}; cold share tr {(out['seg'] == KS).mean():.4f} {tag} {(s == KS).mean():.4f}; "
          f"md5 tr seg {md5(f'{O}/{PRE}tr_seg.npy')} grp {md5(f'{O}/{PRE}tr_grp.npy')} ehc {md5(f'{O}/{PRE}tr_ehc.npy')} | {tag} seg {md5(f'{O}/{PRE}{tag}_seg.npy')} grp {md5(f'{O}/{PRE}{tag}_grp.npy')} ehc {md5(f'{O}/{PRE}{tag}_ehc.npy')}", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "cut": stage_cut(int(sys.argv[2]))
    else: stage_rows(sys.argv[2])
