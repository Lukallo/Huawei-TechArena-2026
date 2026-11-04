# 服部:P5 の 19 メンバーの評価期の日別サポート確認。
# 使い方:python -I tools/hattori/member_days.py <data_dir> <member_dir> <kept.json>
#   <member_dir>/<family>__{val,val_rows,ev,ev_rows}.npy(box2_combo14a_repro.zip の md5.tsv と md5 一致を確認済みのもの)
# 方法:各メンバーの ev スコアを val の経験分布で probit に直す(z = Φ^{-1}(ECDF_val(x))、val 側は val 自身の順位)。
#   val の 0〜2 日目(C4 から)、評価期の 0〜6 日目(C7 から)ごとに、z の平均・sd・スレート内 sd(イベント内の sd の平均)を出す。
#   評価期の後半は「C7 以降最初のイベントが遅いユーザー」なので、構成の違いで全メンバーが同じ向きに動くのは当然。
#   → 19 メンバーの中央値(合意)からのずれ(member − median)で、メンバー固有のずれを見る。
# 判定:評価期 3〜6 日目の (member − median) が、val 0〜2 日目と評価期 0〜2 日目の (member − median) の範囲から
#   平均で 0.05 以上、sd とスレート内 sd で比 5 % 以上はみ出したら「ずれ」。
# MODE=val(既定):ev を val の経験分布で probit に(尺度のずれも見る)。
# MODE=own:ev を ev 自身の経験分布で probit に(融合と同じ:box/gate.py は各側を別々に rankdata / len で正規化する)。
#   融合に効くのは MODE=own の日別の形。MODE=val でしか出ない全体のずれ(例:mg_l1b の +2.9)は融合には入らない。
import sys, os, json, numpy as np
from statistics import NormalDist
T0, DAY = 1737331200, 86400; C4, C7 = T0 + 4 * DAY, T0 + 7 * DAY
D, M, K = sys.argv[1], sys.argv[2], sys.argv[3]
tr = np.load(f"{D}/train.npz"); ev = np.load(f"{D}/eval.npz")
fams = [f["name"] for f in json.load(open(K))]
nd = NormalDist()
ppf = np.vectorize(nd.inv_cdf)

def day_of(rows, Z, cut):
    return ((Z["e_ts"][Z["r_ev"][rows]] - cut) // DAY).astype(int)

def stats(z, rows, Z, days):
    """日ごとの平均・sd・スレート内 sd(rows はイベントごとに 10 行連続)"""
    out = {}
    ev_id = Z["r_ev"][rows]
    order = np.argsort(ev_id, kind="stable"); zs, es, ds = z[order], ev_id[order], days[order]
    assert (es.reshape(-1, 10) == es.reshape(-1, 10)[:, :1]).all()
    zw = zs.reshape(-1, 10); dw = ds.reshape(-1, 10)[:, 0]
    for d in np.unique(dw):
        m = dw == d
        out[int(d)] = (zw[m].mean(), zw[m].std(), zw[m].std(1).mean(), int(m.sum()))
    return out

R = {}
for f in fams:
    xv = np.load(f"{M}/{f}__val.npy").ravel().astype(float); rv = np.load(f"{M}/{f}__val_rows.npy").astype(np.int64)
    xe = np.load(f"{M}/{f}__ev.npy").ravel().astype(float); re_ = np.load(f"{M}/{f}__ev_rows.npy").astype(np.int64)
    srt = np.sort(xv); n = len(srt)
    # val 側:自分の順位、ev 側:val の経験分布での位置(同点は中央)
    qv = (np.searchsorted(srt, xv, "left") + np.searchsorted(srt, xv, "right")) / 2 / n
    if os.environ.get("MODE", "val") == "own":
        se = np.sort(xe); ne = len(se); qe = (np.searchsorted(se, xe, "left") + np.searchsorted(se, xe, "right")) / 2 / ne
    else:
        qe = (np.searchsorted(srt, xe, "left") + np.searchsorted(srt, xe, "right")) / 2 / n
    clip = lambda q: np.clip(q, 0.5 / n, 1 - 0.5 / n)
    zv, ze = ppf(clip(qv)), ppf(clip(qe))
    R[f] = {"val": stats(zv, rv, tr, day_of(rv, tr, C4)), "ev": stats(ze, re_, ev, day_of(re_, ev, C7)),
            "ev_outside": float(((xe < srt[0]) | (xe > srt[-1])).mean())}
    print(f"done {f}", flush=True)

VD, ED = [0, 1, 2], list(range(7))
def col(side, d, k): return np.array([R[f][side][d][k] for f in fams])
med = {(s, d, k): np.median(col(s, d, k)) for s, ds in (("val", VD), ("ev", ED)) for d in ds for k in range(3)}
print("\n# イベント数:val 日 0-2 " + str([R[fams[0]]["val"][d][3] for d in VD]) + "、評価期 日 0-6 " + str([R[fams[0]]["ev"][d][3] for d in ED]))
print("\n# 19 メンバーの中央値(合意):平均 / sd / スレート内 sd")
for s, ds in (("val", VD), ("ev", ED)):
    for d in ds:
        print(f"{s} day {d}: mean {med[(s, d, 0)]:+.3f}  sd {med[(s, d, 1)]:.3f}  within-sd {med[(s, d, 2)]:.3f}")

print("\n# メンバー別:(member − median)。列 = val d0 d1 d2 | ev d0 d1 d2 | ev d3 d4 d5 d6、平均 / sd 比 / スレート内 sd 比")
flags = []
for f in fams:
    dm = {(s, d): R[f][s][d][0] - med[(s, d, 0)] for s, ds in (("val", VD), ("ev", ED)) for d in ds}
    rs = {(s, d): R[f][s][d][1] / med[(s, d, 1)] for s, ds in (("val", VD), ("ev", ED)) for d in ds}
    rw = {(s, d): R[f][s][d][2] / med[(s, d, 2)] for s, ds in (("val", VD), ("ev", ED)) for d in ds}
    ref = [("val", d) for d in VD] + [("ev", d) for d in (0, 1, 2)]; late = [("ev", d) for d in (3, 4, 5, 6)]
    reason = []
    for name, dd, thr, kind in (("mean", dm, 0.05, "diff"), ("sd", rs, 0.05, "ratio"), ("within-sd", rw, 0.05, "ratio")):
        lo = min(dd[r] for r in ref); hi = max(dd[r] for r in ref)
        worst = max(late, key=lambda r: max(dd[r] - hi, lo - dd[r]))
        ex = max(dd[worst] - hi, lo - dd[worst])
        if ex > thr: reason.append(f"{name} {worst[1]} 日目 {dd[worst]:+.3f}(参照範囲 [{lo:+.3f}, {hi:+.3f}])")
    fmt = lambda dd, f_: " ".join(f_(dd[r]) for r in [("val", d) for d in VD]) + " | " + " ".join(f_(dd[("ev", d)]) for d in (0, 1, 2)) + " | " + " ".join(f_(dd[("ev", d)]) for d in (3, 4, 5, 6))
    print(f"{f:22s} mean {fmt(dm, lambda v: f'{v:+.3f}')}")
    print(f"{'':22s} sd   {fmt(rs, lambda v: f'{v:.3f}')}")
    print(f"{'':22s} wsd  {fmt(rw, lambda v: f'{v:.3f}')}   ev outside val range {R[f]['ev_outside']:.4f}")
    if reason: flags.append((f, reason))
print("\n# 評価期 3〜6 日目でずれるメンバー")
if not flags: print("なし")
for f, r in flags: print(f"{f}: " + "; ".join(r))
print("DONE")
