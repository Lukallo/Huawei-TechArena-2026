"""Day-0-only aggressive warm rule: prereg test (PREREG.md) + mechanism. python day0.py > day0.txt"""
import sys, os, hashlib, numpy as np, pandas as pd
S = "C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad"
INP = "C:/Users/luka/Documents/Huawei/phase-2-round-2-input"; LAB = "C:/Users/luka/Documents/Huawei/phase-2-round-2-labels.csv"
CS = ["k4", "k6", "miss_m0.2_d0.1", "miss_m0.2_d0.05", "miss_m0.2_d0.2", "miss_m0.3_d0.1"]; XS = [12, 24, 36]
def path(n):
    p = f"{S}/r4dry/p_{n}.csv"; return p if os.path.exists(p) else f"{S}/sweep_r2/p_{n}.csv"
lab = pd.read_csv(LAB, dtype={"timestamp": np.int64})
x = pd.read_csv(f"{INP}/x_pred.csv", dtype={"timestamp": np.int64}); T0 = x.timestamp.min()
ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"), clicked=("clicked", "max"),
                                 slate=("itemID", "size"))
ck = lab[lab.clicked == 1][["event_id", "itemID"]].rename(columns={"itemID": "ci"})
ev = ev.reset_index().merge(ck, on="event_id", how="left").merge(x, on=["user_id", "timestamp"], how="inner")
slates = lab[lab.event_id.isin(ev.event_id)].groupby("event_id").itemID.apply(frozenset)
c = ev[ev.clicked == 1].reset_index(drop=True)
P = {n: pd.read_csv(path(n), dtype=str).set_index("rowid").itemID for n in ["ref"] + CS}
pick = {n: c.rowid.map(P[n]).to_numpy() for n in P}
hit = {n: (pick[n] == c.ci.to_numpy()).astype(float) for n in P}
hrs = (c.timestamp.to_numpy() - T0) / 3600.0
md = c.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 4).to_numpy(); half = md % 2
u = pd.factorize(c.user_id)[0]; U = u.max() + 1
def stat(d, m):
    g = np.bincount(u[m], weights=d[m], minlength=U); n = m.sum()
    return d[m].mean() * 100, np.sqrt((np.bincount(u[m], minlength=U) > 0).sum()) * g[np.bincount(u[m], minlength=U) > 0].std() / n * 100
def hyb(C, X, early=None):
    e = hrs < X if early is None else early
    return np.where(e, hit[C], hit["ref"]) - hit["ref"]
print(f"T0 {T0}; clicked rows {len(c)}; rows with hrs<12/24/36: {[(hrs<X).sum() for X in XS]}")
print("\n== full round 2 (all users), hybrid diff vs ref (pts, SE); C-everywhere for comparison ==")
for C in CS:
    print(f"  {C:16s} " + "  ".join(f"X{X}: {stat(hyb(C,X), np.ones(len(c),bool))[0]:+.2f} ({stat(hyb(C,X), np.ones(len(c),bool))[1]:.2f})" for X in XS)
          + f"   everywhere {stat(hit[C]-hit['ref'], np.ones(len(c),bool))[0]:+.2f}")
rng = np.random.default_rng(11)
for sel, conf in ((0, 1), (1, 0)):
    tag = "PRIMARY" if sel == 0 else "reverse (report only)"
    ms, mc = half == sel, half == conf
    tab = {(C, X): stat(hyb(C, X), ms) for C in CS for X in XS}
    (C, X), (ds, ss) = max(tab.items(), key=lambda kv: kv[1][0])
    dc, sc = stat(hyb(C, X), mc)
    subs = sorted(set(md[mc])); sa = stat(hyb(C, X), mc & (md == subs[0]))[0]; sb = stat(hyb(C, X), mc & (md == subs[1]))[0]
    # shuffled control: permute the early flag across the confirm rows
    e = hrs < X; idx = np.where(mc)[0]; ctl = []
    for _ in range(500):
        ee = e.copy(); ee[idx] = rng.permutation(e[idx]); ctl.append(stat(hyb(C, X, ee), mc)[0])
    ctl = np.array(ctl); q = np.quantile(ctl, 0.975)
    ev_ = stat(hit[C] - hit["ref"], mc)[0]
    late = hrs >= (hrs.max() - X); dl = stat(hyb(C, X, late), mc)[0]
    ok = dc >= 0.2 and dc >= 2 * sc and sa > 0 and sb > 0 and dc > q
    print(f"\n== {tag}: select half {sel} -> confirm half {conf} ==")
    print("  select table: " + " ".join(f"{k[0]}/X{k[1]}:{v[0]:+.2f}" for k, v in sorted(tab.items(), key=lambda kv: -kv[1][0])[:8]))
    print(f"  selected {C} X={X}: select {ds:+.2f} ({ss:.2f}) | confirm {dc:+.2f} ({sc:.2f}) z {dc/sc:.2f}; confirm sub-halves {sa:+.2f}/{sb:+.2f}")
    print(f"  shuffled control (500): mean {ctl.mean():+.3f} sd {ctl.std():.3f} q97.5 {q:+.3f}; C-everywhere on confirm {ev_:+.2f}; "
          f"C only in last {X} h {dl:+.2f}")
    print(f"  VERDICT ({tag}): {'PASS' if ok else 'FAIL'}  [a: >=0.2 & >=2SE {dc>=0.2 and dc>=2*sc}, b: sub-halves {sa>0 and sb>0}, c: > shuffle q97.5 {dc>q}]")

# ---------- mechanism ----------
print("\n== mechanism: rows where C pick != ref pick (C = k6 and m0.2_d0.1), gain per changed row (pts) ==")
fb = pd.read_csv(f"{INP}/feedback_long.csv", usecols=["user_id", "timestamp", "itemID", "clicked"])
last_ev = fb.groupby("user_id").timestamp.max()
gap = (T0 - c.user_id.map(last_ev)).to_numpy() / 86400.0                      # days since the user's last feedback event
fc = fb[fb.clicked == 1].sort_values("timestamp")
last_click_item = fc.groupby("user_id").itemID.last()
lci = c.user_id.map(last_click_item).to_numpy()
on = lambda n: np.array([p in slates.get(e, frozenset()) for p, e in zip(pick[n], c.event_id)])
onr = on("ref")
for C in ("k6", "miss_m0.2_d0.1"):
    ch = pick[C] != pick["ref"]; onc = on(C); g = hit[C] - hit["ref"]
    print(f"\n  {C}: changed rows {ch.sum()} ({ch.mean()*100:.1f} % of clicked rows)")
    for lo, hi in ((0, 6), (6, 12), (12, 24), (24, 48), (48, 72), (72, 96), (96, 121)):
        m = ch & (hrs >= lo) & (hrs < hi)
        if m.sum() == 0: continue
        print(f"    h[{lo:3d},{hi:3d}) n {m.sum():5d} gain/changed {g[m].mean()*100:+6.2f}  hitC {hit[C][m].mean()*100:5.1f} hitRef {hit['ref'][m].mean()*100:5.1f}"
              f"  onslate C {onc[m].mean()*100:5.1f} ref {onr[m].mean()*100:5.1f}  clicked==user's last pre-cutoff click {(c.ci.to_numpy()[m]==lci[m]).mean()*100:5.1f}"
              f"  C==last click {(pick[C][m]==lci[m]).mean()*100:5.1f} ref==last {(pick['ref'][m]==lci[m]).mean()*100:5.1f}")
    print("    day-0 (h<24) changed rows by user's pre-cutoff gap; and later days by gap:")
    for lo, hi in ((0, 1), (1, 3), (3, 1e9)):
        for nm, mm in (("h<24", hrs < 24), ("h>=48", hrs >= 48)):
            m = ch & mm & (gap >= lo) & (gap < hi)
            if m.sum() == 0: continue
            print(f"      gap[{lo},{hi if hi<1e8 else 'inf'}) {nm:5s} n {m.sum():5d} gain/changed {g[m].mean()*100:+6.2f}")
    # time since last event = gap + hours since T0: does that explain it better than the round clock?
    tsl = gap + hrs / 24
    print("    by days since the user's last event (gap + days since T0), all changed rows:")
    for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 5), (5, 1e9)):
        for nm, mm in (("h<24", hrs < 24), ("h>=24", hrs >= 24)):
            m = ch & mm & (tsl >= lo) & (tsl < hi)
            if m.sum() < 50: continue
            print(f"      tsl[{lo},{hi if hi<1e8 else 'inf'}) {nm:5s} n {m.sum():5d} gain/changed {g[m].mean()*100:+6.2f}")
print("\n  slate size (clicked rows) by day:", [round(c.slate[(hrs >= 24*k) & (hrs < 24*(k+1))].mean(), 3) for k in range(5)],
      " all events:", [round(ev.slate[((ev.timestamp - T0)/3600 >= 24*k) & ((ev.timestamp - T0)/3600 < 24*(k+1))].mean(), 3) for k in range(5)])
print("  click rate by day:", [round(ev.clicked[((ev.timestamp - T0)/3600 >= 24*k) & ((ev.timestamp - T0)/3600 < 24*(k+1))].mean(), 3) for k in range(5)])
print("  clicked == user's last pre-cutoff click, all clicked known rows, by day:",
      [round(np.nanmean((c.ci.to_numpy() == lci)[(hrs >= 24*k) & (hrs < 24*(k+1)) & pd.notna(lci)]) * 100, 1) for k in range(5)])
