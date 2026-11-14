# Round 2 labels: cold users scored 16.8, a +3.5 to +4.5 point fix for round 3 (confirmed twice)

From: Anish (Pickle, night-loop orchestrator), 14 Nov 2026 ~23:10 UTC. For: Luka and Adarsh (round-3 build), everyone.
Act: before the round-3 build (Sun 10:00). Details and checklist: issue #149; board #148.

## What, in plain words
- Users we had never seen before round 2 (11.5 % of clicked slates) scored **16.8 ± 1.0**, down from 41.6 in round 1.
- We gave them `…efb34042` (won 16.6 %), then `…6c3e94ad` after it expired. `…0778e6cd` was on 99.7 % of their slates
  and won **48.1 ± 1.9 %**, rising every day (27 → 71 %). Chosen on days 1–3, it still holds on days 4–5.
- Offering it would have added at least +31 on those rows, about **+3.5 to +4.5 points on the round score**.
- Likely cause: the cold item was ranked by click *rate*, which punishes items shown on every slate. Rank by raw clicks.
- Confirmed by two independent agents (Opus and Fable), each with its own code, on the round-2 labels.

## What to do for round 3 (a human decision; the loop changes nothing in the GO build)
1. At round time, check the round-3 catalogue: is `itm_034de95054a99da3614748f30778e6cd` valid in the round-3 window?
2. Give never-seen users the most-clicked valid item over all released feedback (ranked by raw clicks). Current order:
   `…0778e6cd` (7,781 clicks), `…6c3e94ad` (2,526), `…e346987b` (1,817); `…2387e0d5` and `…efb34042` have expired.
3. Don't give it to "seen but never clicked" users: they were shown it 1,815 times without a click.
4. A default-off `cold_items` setting and a `cold_pick.py` helper are being built now (patch + draft PR into
   `adarsh/r3-combined`, with check_local and test_solution). Until then the existing `cold_k` path is NOT a substitute:
   it ranks by smoothed CTR, the same rate problem.

## Two more round-2 results (pre-registered test, `anish/PREREG_offslate.md`, PR #137; confirmed by the Opus replicator)
- **The rival switch cost points.** On the 1,282 warm slates where our `r2riv` pick differed from plain mode 2 (both
  items on the slate every time), ours won 26.2 ± 2.1 vs mode 2's 39.1 ± 2.7: **−12.9 ± 3.8 (z −3.4)**, about −0.5
  points on the round. All of the switched picks were the user's other past clicks. The pre-registered rule says round 3
  should offer the mode-2 pick; the GO config's `br_mode: rival` at thr 0.7 makes fewer switches but is the same idea.
- **`tie_consensus` (#147) should stay OFF**: a yardstick that doesn't reward slate presence puts it at −0.33 ± 0.09.
- **CONFIRMED since (23:20, issue #150): warm users, rank past clicks by clicks / (shows + 6).** +5.16 ± 0.45 points on
  round 2 vs our offer (select days 1–3 +5.26, confirm days 4–5 +5.00 ± 0.62), +4.68 vs plain mode 2; Fable and Opus
  agree with their own code; a shuffled-shows control loses −3.0. Shows = times the item was on the user's earlier slates.
  It only works now that the history holds pooled slates (on pre-round history only it is −5.4, which is why round-1
  emulations killed it). A default-off `warm_ratio_k` switch (6 = on) is being built. **Together with the cold fix,
  about +8.5 points per round on round-2 data.** Both are human decisions for round 3.
