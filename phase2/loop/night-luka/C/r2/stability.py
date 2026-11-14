"""Q1 + Q2 on round 2: selection stability across day splits, and null (sign-flip) false-pass rate of decision rules.
Run: python stability.py > stability.txt"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hitlib import load, user_sums, diff_se
S = "C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad"
INP = "C:/Users/luka/Documents/Huawei/phase-2-round-2-input"; LAB = "C:/Users/luka/Documents/Huawei/phase-2-round-2-labels.csv"
R4 = ["ref", "miss_m0.1_d0.2", "miss_m0.2_d0.1", "miss_m0.2_d0.2", "miss_m0.05_d0.2", "miss_m0.3_d0.1",
      "k4", "k6", "k8", "k12", "mode2_only_warm", "no_new_user_rule", "altA", "altB"]
EXTRA = ["miss_m0.05_d0.05", "miss_m0.05_d0.1", "miss_m0.1_d0.05", "miss_m0.2_d0.05", "miss_m0_d0.1", "miss_m0.1_d0"]
preds = {n: f"{S}/r4dry/p_{n}.csv" for n in R4}
preds.update({n: f"{S}/sweep_r2/p_{n}.csv" for n in EXTRA})
c, H, names = load(INP, LAB, preds)
D = H - H[:, [0]]                      # paired diff vs ref (round-3 config)
day, half = c.day.to_numpy(), c.half.to_numpy()
print("clicked rows", len(c), "rows/day", np.bincount(day).tolist(), "configs", len(names))
r4idx = [names.index(n) for n in R4[1:]]; allidx = list(range(1, len(names)))
u = pd.factorize(c.user_id)[0]; U = u.max() + 1
def G(mask):                            # per-user summed diffs [U x K], row count
    g = np.zeros((U, D.shape[1])); np.add.at(g, u[mask], D[mask]); return g, mask.sum()
ALL = np.ones(len(c), bool)
gA, nA = G(ALL); dA, sA = diff_se(gA, nA)
print("\n== full round 2, diff vs ref (pts, SE) ==")
for j in allidx: print(f"  {names[j]:20s} {dA[j]:+.2f} ({sA[j]:.2f})")

# ---------- Q1a deterministic splits ----------
SPLITS = {"d01|d234": (day <= 1, day >= 2), "d234|d01": (day >= 2, day <= 1),
          "d012|d34": (day <= 2, day >= 3), "d34|d012": (day >= 3, day <= 2),
          "h0|h1": (half == 0, half == 1), "h1|h0": (half == 1, half == 0)}
def rule(g_sel, n_sel, sel_mask, idx, z=2.0, need_halves=True, need_days=False, min_gain=0.0):
    """Decision rule on the select data: candidates with d > z*SE, d > min_gain, (both md5 halves > 0), (early/late days > 0).
    Returns index of best passing candidate (by d) or None."""
    d, se = diff_se(g_sel, n_sel)
    ok = (d > z * se) & (d > min_gain) & (se > 0)
    if need_halves:
        for h in (0, 1):
            m = sel_mask & (half == h); gh, nh = G(m); ok &= gh.sum(0) > 0
    if need_days:
        dd = day[sel_mask]; mid = np.median(dd)
        for m in (sel_mask & (day <= mid), sel_mask & (day > mid)):
            if m.sum() == 0: continue
            gh, nh = G(m); ok &= gh.sum(0) > 0
    cand = [j for j in idx if ok[j]]
    return max(cand, key=lambda j: d[j]) if cand else None
print("\n== Q1a: select on first part, confirm on second (diff vs ref, pts (SE)) ==")
for nm, (ms, mc) in SPLITS.items():
    gs, ns = G(ms); gc, nc = G(mc); ds, ss = diff_se(gs, ns); dc, sc = diff_se(gc, nc)
    for setn, idx in (("r4", r4idx), ("wide", allidx)):
        w = max(idx, key=lambda j: ds[j]); rk = sorted(idx, key=lambda j: -dc[j]).index(w) + 1
        bc = max(idx, key=lambda j: dc[j])
        r = rule(gs, ns, ms, idx)
        rtxt = "keep ref" if r is None else f"SWITCH {names[r]} sel {ds[r]:+.2f}({ss[r]:.2f}) conf {dc[r]:+.2f}({sc[r]:.2f})"
        print(f"  {nm:10s} {setn:4s} sel-winner {names[w]:16s} sel {ds[w]:+.2f}({ss[w]:.2f}) conf {dc[w]:+.2f}({sc[w]:.2f}) "
              f"conf-rank {rk}/{len(idx)} | conf-best {names[bc]} {dc[bc]:+.2f} | rule: {rtxt}")
print("\n  per-config select/confirm table for d01|d234 and d012|d34:")
for nm in ("d01|d234", "d012|d34"):
    ms, mc = SPLITS[nm]; ds, ss = diff_se(*G(ms)); dc, sc = diff_se(*G(mc))
    print("   ", nm, " ".join(f"{names[j]}:{ds[j]:+.2f}/{dc[j]:+.2f}" for j in allidx))
corr = {}
for nm in ("d01|d234", "d012|d34", "h0|h1"):
    ms, mc = SPLITS[nm]; ds, _ = diff_se(*G(ms)); dc, _ = diff_se(*G(mc))
    corr[nm] = np.corrcoef(ds[allidx], dc[allidx])[0, 1]
print("  select-vs-confirm correlation of diffs across configs (wide set incl. ablations):", {k: round(v, 3) for k, v in corr.items()})
near = [j for j in allidx if abs(dA[j]) < 1.0]
for nm in ("d01|d234", "d012|d34", "h0|h1"):
    ms, mc = SPLITS[nm]; ds, _ = diff_se(*G(ms)); dc, _ = diff_se(*G(mc))
    print(f"  corr among near-ref configs (|d|<1, n={len(near)}) {nm}: {np.corrcoef(ds[near], dc[near])[0,1]:.3f}")

# ---------- Q1b user-bootstrap of the day-split decision ----------
print("\n== Q1b: user bootstrap (B=400): select on early days, apply rule, outcome on late days ==")
rng = np.random.default_rng(1)
RULES = {"2SE+halves": dict(z=2.0), "2.5SE+halves": dict(z=2.5), "2SE+halves+days": dict(z=2.0, need_days=True),
         "2.5SE+halves+days+0.3": dict(z=2.5, need_days=True, min_gain=0.3), "argmax(no rule)": None}
for nm in ("d01|d234", "d012|d34"):
    ms, mc = SPLITS[nm]
    gS, nS = G(ms); gC, nC = G(mc)
    # half / day subgroup per-user sums for fast bootstrap
    sub = {}
    for h in (0, 1): sub[("h", h)] = G(ms & (half == h))[0]
    dd = day[ms]; mid = np.median(dd)
    sub["e"] = G(ms & (day <= mid))[0]; sub["l"] = G(ms & (day > mid))[0]
    nrow_u_S = np.bincount(u[ms], minlength=U).astype(float); nrow_u_C = np.bincount(u[mc], minlength=U).astype(float)
    for setn, idx in (("r4", r4idx), ("wide", allidx)):
        res = {k: [] for k in RULES}
        for b in range(400):
            w = rng.integers(0, U, U); cnt = np.bincount(w, minlength=U).astype(float)
            Ns, Nc = (cnt * nrow_u_S).sum(), (cnt * nrow_u_C).sum()
            gs = gS * cnt[:, None]; d = gs.sum(0) / Ns * 100
            # cluster SE on the resample: weight users by count
            gbar = gs.sum(0) / U
            se = np.sqrt((cnt[:, None] * (gS - gbar) ** 2).sum(0)) / Ns * 100
            dc = (gC * cnt[:, None]).sum(0) / Nc * 100
            hp = [(sub[("h", h)] * cnt[:, None]).sum(0) > 0 for h in (0, 1)]
            dp = [(sub[k] * cnt[:, None]).sum(0) > 0 for k in ("e", "l")]
            for rn, kw in RULES.items():
                if kw is None:
                    j = max(idx, key=lambda j: d[j]); res[rn].append((1, dc[j])); continue
                ok = (d > kw.get("z", 2) * se) & (d > kw.get("min_gain", 0)) & hp[0] & hp[1]
                if kw.get("need_days"): ok &= dp[0] & dp[1]
                cand = [j for j in idx if ok[j]]
                if cand: j = max(cand, key=lambda j: d[j]); res[rn].append((1, dc[j]))
                else: res[rn].append((0, 0.0))
        for rn, r in res.items():
            r = np.array(r); sw = r[:, 0] == 1
            lose = (r[sw, 1] < 0).mean() if sw.any() else float("nan")
            print(f"  {nm:9s} {setn:4s} {rn:24s} switch {sw.mean()*100:5.1f}%  P(conf<0|switch) {lose*100:5.1f}%  "
                  f"mean conf gain|switch {r[sw,1].mean() if sw.any() else float('nan'):+.3f}  E[gain] {r[:,1].mean():+.3f}")

# ---------- Q2 sign-flip null on the full round ----------
print("\n== Q2: sign-flip null (per-user sign flip of all diffs, B=2000): false PASS rate of the rule on full round 2 ==")
gH = [G(half == h)[0] for h in (0, 1)]
gE = {"d01": G(day <= 1)[0], "d234": G(day >= 2)[0], "d012": G(day <= 2)[0], "d34": G(day >= 3)[0]}
RN = {"2SE+halves (current)": dict(z=2.0), "2.5SE+halves": dict(z=2.5), "3SE+halves": dict(z=3.0),
      "2SE+halves+both daysplits": dict(z=2.0, days=True), "2.5SE+halves+both daysplits": dict(z=2.5, days=True),
      "2.5SE+halves+daysplits+0.3": dict(z=2.5, days=True, mg=0.3), "2SE+halves+daysplits+0.2": dict(z=2.0, days=True, mg=0.2)}
for setn, idx in (("r4", r4idx), ("wide", allidx)):
    cnt = {k: 0 for k in RN}; single = {k: 0 for k in RN}
    B = 2000
    for b in range(B):
        s = rng.choice([-1.0, 1.0], U)[:, None]
        g = gA * s; d = g.sum(0) / nA * 100; se = np.sqrt(U) * g.std(0) / nA * 100
        hp = (gH[0] * s).sum(0) > 0, (gH[1] * s).sum(0) > 0
        dp = [(gE[k] * s).sum(0) > 0 for k in gE]
        for rn, kw in RN.items():
            ok = (d > kw["z"] * se) & (se > 0) & hp[0] & hp[1] & (d > kw.get("mg", 0))
            if kw.get("days"): ok &= dp[0] & dp[1] & dp[2] & dp[3]
            if any(ok[j] for j in idx): cnt[rn] += 1
            if ok[idx[0]]: single[rn] += 1
    print(f"  set {setn} ({len(idx)} candidates):")
    for rn in RN: print(f"    {rn:30s} family false-PASS {cnt[rn]/B*100:5.2f}%   single-candidate {single[rn]/B*100:5.2f}%")
print("\n  actual full-round-2 verdicts under each rule (wide set):")
for rn, kw in RN.items():
    hp = gH[0].sum(0) > 0, gH[1].sum(0) > 0; dp = [gE[k].sum(0) > 0 for k in gE]
    ok = (dA > kw["z"] * sA) & (sA > 0) & hp[0] & hp[1] & (dA > kw.get("mg", 0))
    if kw.get("days"): ok &= dp[0] & dp[1] & dp[2] & dp[3]
    print(f"    {rn:30s} pass: {[names[j] for j in allidx if ok[j]]}")
