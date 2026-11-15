# Nami2 r1b: fallback item for rows with history but no valid past click (OLD base, emulation). Result: NOTHING.

Script probe.py (python probe.py 0 1 2 3 -> log_T0123.txt, res_0_1_2_3.csv); r2check.py (what round 2 offered).
Frames: history < R0+T days, test = clicked round-1 rows >= T. Segments: nev (history, never clicked), exp (clicks all
expired, natural), sim / sim_out (warm users, past-click items masked; sim_out = rows whose click is outside them) = PROXY.
Baseline: our realised r1 offer (lane A proxy; lane A model not available locally). For sim the base is the day count hit.
Natural rows are tiny: nev 83 / 333 / 134 / 59 (T=0/1/2/3), exp 19 / 8 / 2 / 1.

Facts: lane A in round 1 gave nev users the all-history count hit (T=0, 100 %), which is the 1-day hit at T>=1 (100 %).
In round 2 the build gave cold+nev+exp rows a high-CTR, rarely-shown item instead (b34042 CTR 0.18 on 1.1k slates, then
3e94ad after it expired), not the consensus hit (87e0d5, on ~all 15k slates of the last day) - r2check.py.

24 variants (hit windows, CTR hit, unseen hit / alt_hits-like hit2_if_seenK and nexthit_if_seenK, rival-shown items,
co-click / successor / co x rival for expired). dLB vs base, segment-level:
- nev: every variant <= 0 at T=0-2 except nexthit_if_seen1 +2.24 (6.28) T=2; at T=3 (n=59) hit2/nexthit +17-19 (SE 9-10)
  but -17..-34 at T=0/1. Sign flips by frame: noise. Shown-most-to-user items lose (-3..-9), as expected (dead pick).
- sim_out: co_x_riv +1.04 (0.34) / successor +1.10 (0.39) at T=0 only, but there the base (1-day hit) is wrong and the
  all-history hit is +36; at T=1-3 all of co_click / successor / co_x_riv are -0.3..-4.2. hit2_if_seen4 +1.10 (1.42) at
  T=3 only, -4.7 / -12.4 at T=1/2.
- Under LB the consensus hit wins because rivals put it on every slate; any non-consensus item is scored only when
  rivals offered it. Real-round value of a non-consensus pick is not measurable here -> needs round-2 exact replay.
Scaled to the whole round (4.5 % of rows) even the best number is < +0.05. No idea clears the bar.
