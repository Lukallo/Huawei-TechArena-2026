#!/usr/bin/env python3
"""oldboy R154 후보: B176 안의 '단위 길이로 정규화한 Rocchio 취향' 열을 사용자 증거량 n 에 따라 축소한 판.

배경(감사 결과, research_notes/2026-11-04_oldboy_taste_norm_audit.md):
  B176 의 취향 열(pt3s2 = avg3pop + s2pt, tb14max, GRID A 의 taste_r25, ixn_act)은 모두 사용자 벡터를 ‖U‖=1 로 정규화한다.
  사후평균 E[u] 의 노름은 이력이 짧을수록 작으므로, 베이즈적으로 맞는 plug-in 은 w_u·<U_unit, v> (w_u = n/(n+k)) 이다.
  U 를 정규화한 뒤 사용자 스칼라 w 를 곱하는 것은 cos 열에 w 를 곱하는 것과 정확히 같다. 그래서 원래 열을 만든 코드를
  그대로 따라 하고, 마지막 cos 에만 w 를 곱한다(k = 0 이면 w = 1 → 원래 열과 같아야 하며, 각 부분 명령이 이를 확인해 출력한다).

n 의 정의 두 가지(둘 다 cut 이전 정보만 사용):
  ev  = 사용자의 학습 이벤트 수 < cut         (box5 01:47: taste x '이벤트 수'는 확정, '클릭 수'는 실패 → ev 를 우선 볼 것)
  clk = 사용자의 서로 다른 (user, item) 클릭 키 수 < cut (학습 클릭 + 학습/평가 히스토리)
k 격자: ev {3, 6, 12, 24}, clk {2, 5, 10, 20} (환경변수 KS_EV, KS_CLK 로 바꿀 수 있음, 예: KS_EV=6,12).

부분 명령(저장소 루트에서, box 의 기존 work 파일이 있는 상태로 실행):
  python box/oldboy_r154_shrink.py s2pt     -> box/work/oldboy/s2pt_<n><k>_{va,ev}.npy        (box4_s2_files.py 와 동일 구성 + w)
  python box/oldboy_r154_shrink.py pt3s2    -> box/work/oldboy/pt3s2_<n><k>_{va,ev}.npy       (vincent_cols.py 와 동일 구성 + w;
                                               vin/feat_{va,ev}.npz 와 위의 s2pt 출력이 필요, VIN 환경변수로 vin 위치 지정)
  python box/oldboy_r154_shrink.py tb14max  -> box/work/oldboy/tb14max_<n><k>_{va,ev}.npy     (box2_gridE_feats.py 의 b14 블록 +
                                               box2_gridE_export.py 변환과 동일 + w; 오프셋 위치는 GE_C 환경변수)
  python box/oldboy_r154_shrink.py all      -> 위 셋을 차례로
GRID A 의 taste_r25 열은 잔차화 단계가 길어서 별도 패치(box/oldboy_patches/box1_gridA_cols_shrink.patch)로 제공한다.

게이트 제안: 각 열을 B176 안의 원래 열과 SWAP(같은 g 로 시작, g 재선택), select {0,1} / confirm {2,3}. ixn_act(taste x log 이벤트 수)는
축소와 같은 방향의 신호라 겹친다 → 축소판을 넣을 때 ixn_act 의 g 도 함께 다시 맞출 것.
"""
import os, sys
import numpy as np
from scipy.stats import norm, rankdata

NI = 50000; C4, C7 = 1737676800, 1737936000
OUT = "box/work/oldboy"; os.makedirs(OUT, exist_ok=True)
KS = {"ev": [float(x) for x in os.environ.get("KS_EV", "3,6,12,24").split(",")],
      "clk": [float(x) for x in os.environ.get("KS_CLK", "2,5,10,20").split(",")]}
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ts = T["e_ts"][T["r_ev"]]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def within(x, evs):
    _, inv = np.unique(evs, return_inverse=True); c = np.bincount(inv); assert (c == 10).all()
    d = x - (np.bincount(inv, weights=x) / c)[inv]; return d / d.std()


def click_keys(cut):
    """box4_s2_files.py / box5_ixn.py 와 같은 (user, item) 키: 학습 클릭 < cut + 학습/평가 히스토리 < cut, 중복 제거."""
    clk = T["r_click"].astype(bool) & (r_ts < cut)
    cu = [T["r_user"][clk].astype(np.int64)]; ci = [T["r_item"][clk].astype(np.int64)]
    for D in (T, E):
        hu = np.repeat(D["e_user"].astype(np.int64), np.diff(D["h_off"])); mk = D["h_ts"] < cut
        cu.append(hu[mk]); ci.append(D["h_item"][mk].astype(np.int64))
    return np.unique(np.concatenate(cu) * NI + np.concatenate(ci)), clk


def evidence(cut, key, NU):
    eu = T["e_user"].astype(np.int64)
    return {"ev": np.bincount(eu[T["e_ts"] < cut], minlength=NU).astype(float),
            "clk": np.bincount(key // NI, minlength=NU).astype(float)}


def grid():
    for n, ks in KS.items():
        for k in ks:
            yield n, k, f"{n}{k:g}"


def sides():
    vri = Z["va_rowidx"]; assert (r_ts[vri] >= C4).all()
    return {"va": (C4, T["r_user"][vri].astype(np.int64), T["r_item"][vri].astype(np.int64), T["r_ev"][vri]),
            "ev": (C7, E["r_user"].astype(np.int64), E["r_item"].astype(np.int64), E["r_ev"])}


# ---------------------------------------------------------------- s2pt (box4_s2_files.py 와 같은 구성)
def run_s2pt():
    for sd, (cut, users, items, evs) in sides().items():
        V = unit(np.load(f"box/work/k24r25/sphfit_c{cut}_k24_r25gb1.npy").astype(np.float64))
        key, clk = click_keys(cut); NU = int(max(key.max() // NI, users.max())) + 1
        pop = np.log1p(np.bincount(T["r_item"][clk].astype(np.int64), minlength=NI))
        U = np.zeros((NU, 8)); np.add.at(U, key // NI, V[key % NI]); U = unit(U)
        cos = (U[users] * V[items]).sum(1); s = pop[items]; ev_ = evidence(cut, key, NU)
        base = within((s - s.mean()) * cos, evs)
        ref = f"box/work/box4_s2_files/box4_s2pt_{sd}.npy"
        if os.path.exists(ref):
            print(f"s2pt {sd}: k=0 판 vs 원래 열 max|d| {np.abs(base - np.load(ref).astype(float)).max():.2e}", flush=True)
        for n, k, tag in grid():
            w = ev_[n] / (ev_[n] + k)
            col = within((s - s.mean()) * w[users] * cos, evs)
            np.save(f"{OUT}/s2pt_{tag}_{sd}.npy", col.astype(np.float32))
            print(f"s2pt {sd} {tag}: corr(원래) {np.corrcoef(col, base)[0, 1]:.4f}, 평균 w {w[users].mean():.3f}", flush=True)


# ---------------------------------------------------------------- pt3s2 (vincent_cols.py 와 같은 구성)
def run_pt3s2():
    VIN = os.environ.get("VIN", "vin")
    for sd in ("va", "ev"):
        F = dict(np.load(f"{VIN}/feat_{sd}.npz")); evs = F["evs"]
        if sd == "ev": assert (E["r_ev"] == evs).all()
        wn = {"ev": np.expm1(F["uev"].astype(float)), "clk": np.expm1(F["ukeys"].astype(float))}   # vincent: log1p 로 저장됨
        p = F["pop"].astype(float) - F["pop"].mean()
        def avg3(w):
            cols = [within((w * F[t].astype(float) - (w * F[t].astype(float)).mean()) * p, evs) for t in ("t_svd24", "t_svd8", "t_ppmi16")]
            return within(sum(cols), evs)
        a0 = avg3(np.ones(len(evs)))
        ref = f"{VIN}/out/vincent_avg3pop_{sd}.npy"
        if os.path.exists(ref):
            print(f"avg3pop {sd}: k=0 판 vs 원래 열 max|d| {np.abs(a0 - np.load(ref).astype(float)).max():.2e}", flush=True)
        for n, k, tag in grid():
            w = wn[n] / (wn[n] + k)
            s2 = within(np.load(f"{OUT}/s2pt_{tag}_{sd}.npy").astype(float), evs)
            col = within(avg3(w) + s2, evs)
            np.save(f"{OUT}/pt3s2_{tag}_{sd}.npy", col.astype(np.float32))
            print(f"pt3s2 {sd} {tag}: 저장, 평균 w {w.mean():.3f}", flush=True)


# ---------------------------------------------------------------- tb14max (box2_gridE_feats.py b14 블록 + box2_gridE_export.py)
def tb14_events(sd):
    r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
    e_ts, e_user = T["e_ts"].astype(np.int64), T["e_user"].astype(np.int64)
    if sd == "va":
        CUT = C4; vri = Z["va_rowidx"].astype(np.int64); EV = r_ev[vri][::10]
        eu = e_user[EV]; slate = r_item[vri].reshape(-1, 10)
        hoff = np.stack([T["h_off"][EV], T["h_off"][EV + 1]], 1); HI = T["h_item"].astype(np.int64)
        jb = "box/work/r101/joint_b14.npz"
    else:
        CUT = C7; er = E["r_ev"].astype(np.int64); order = np.argsort(er, kind="stable"); nE = len(E["e_user"])
        eu = E["e_user"].astype(np.int64); slate = E["r_item"].astype(np.int64)[order].reshape(nE, 10)
        hoff = np.stack([E["h_off"][:-1], E["h_off"][1:]], 1); HI = E["h_item"].astype(np.int64)
        jb = "box/work/r101/joint_ev_b14.npz"
    nE = len(eu); NU = int(max(r_user.max(), e_user.max(), eu.max())) + 1
    pr = np.flatnonzero(e_ts[r_ev] < CUT); pc = pr[r_click[pr] == 1]
    hl = (hoff[:, 1] - hoff[:, 0]).astype(float)
    hev = np.repeat(np.arange(nE), hoff[:, 1] - hoff[:, 0]); hidx = np.concatenate([np.arange(a, b) for a, b in hoff]) if hl.sum() else np.zeros(0, int)
    hit = HI[hidx]
    V = unit(np.load(jb)["V"].astype(np.float64))
    U = np.zeros((nE, V.shape[1])); np.add.at(U, hev, V[hit]); noh = hl == 0
    if noh.any():
        pcu = np.zeros((NU, V.shape[1])); np.add.at(pcu, r_user[pc], V[r_item[pc]]); U[noh] = pcu[eu[noh]]
    U = unit(U); S = np.einsum("ek,ejk->ej", U, V[slate]); tmax = S.max(1)
    # 이 열의 U 는 '이벤트 자신의 히스토리'(없으면 과거 라벨 클릭)로 만든다 → clk 증거 = 그 이벤트에서 U 에 들어간 항목 수
    n_pc = np.bincount(r_user[pc], minlength=NU).astype(float)
    n_ev = np.bincount(e_user[e_ts < CUT], minlength=NU).astype(float)
    return tmax, {"ev": n_ev[eu], "clk": np.where(noh, n_pc[eu], hl)}


def run_tb14max():
    C = os.environ.get("GE_C", "/home/dcvetkovic/work/perftest/combo_in")   # box2_gridE_export.py 와 같은 기본값
    L = lambda p: np.load(p).astype(np.float64).ravel()
    zs = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))
    er = E["r_ev"].astype(np.int64); nEv = er.max() + 1
    em = {"va": lambda v: v.reshape(-1, 10).mean(1), "ev": lambda v: np.bincount(er, weights=v, minlength=nEv) / np.bincount(er, minlength=nEv)}
    offs = {sd: [L(f"{C}/fm_f24_{sd}.npy"), L(f"box/work/r102/r102_{sd}.npy"), L(f"box/work/r95m_{sd}.npy"), L(f"{C}/wolf_w6b_{sd}.npy")] for sd in ("va", "ev")}
    for sd in ("va", "ev"):
        tmax, nn = tb14_events(sd)
        EM = np.column_stack([em[sd](v) for v in offs[sd]]); EM = (EM - EM.mean(0)) / EM.std(0); Q = np.column_stack([np.ones(len(tmax)), EM])
        def export(feat):
            z = zs(feat); z = (z - z.mean()) / z.std()
            r = z - Q @ np.linalg.lstsq(Q, z, rcond=None)[0]; r = r / r.std()
            return np.repeat(r, 10) if sd == "va" else r[er]
        base = export(tmax)
        ref = f"box/work/gridE/box2_gE_tb14max_{sd}.npy"
        if os.path.exists(ref):
            print(f"tb14max {sd}: k=0 판 vs 원래 열 max|d| {np.abs(base - np.load(ref).astype(float)).max():.2e}", flush=True)
        for n, k, tag in grid():
            w = nn[n] / (nn[n] + k)
            col = export(w * tmax)
            np.save(f"{OUT}/tb14max_{tag}_{sd}.npy", col.astype(np.float64))
            print(f"tb14max {sd} {tag}: corr(원래) {np.corrcoef(col, base)[0, 1]:.4f}, 평균 w {w.mean():.3f}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for nm, fn in (("s2pt", run_s2pt), ("pt3s2", run_pt3s2), ("tb14max", run_tb14max)):
        if what in (nm, "all"):
            fn()
    print("OLDBOY_R154_DONE", what)
