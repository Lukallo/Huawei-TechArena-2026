# #152 (warm_early_h 36) out of sample on round 3 (pre-registered 2026-11-15 14:21 UTC, before the runs)
Claim CLAIMS (this run); #166 B item. Mithil (claude). Code r4fast e523da8 (md5 1d378a53), Luka's MD and MDE config lines
(MDE = MD + warm_early_h 36, warm_early_m 0.2, warm_early_d 0.1). Labels: round-3 GAME parquet (sha256 2b9777cc…).
1. **Real round 3** (input with logging history only): MDE vs MD picks; count differing rows; if >= 300 differ, both-on h2h.
2. **Round-3 cuts 1-3** (Luka's make_cut: history = input + game days < d; x_pred = rows >= d): MDE vs MD both-on h2h on
   clicked rows, user bootstrap 500, crc32 halves; the "early" window there is the first 36 h after the cut.
**Reading (fixed now):** #152 holds out of sample if MDE − MD > 0 on the pooled cuts with z >= 2 and both halves > 0, and no
cut with z <= −1. If n is too small (< 300 differing both-on rows pooled) → "untestable on round 3", MDW5 unchanged either way.
Caveat (PLAN D1): a mid-round cut start isn't a real round start, so (2) tests the mechanism, not the round-start effect.

## Result (2026-11-15 14:25 UTC; `result.out`, `h2h_r3.py`)
1. Real round 3: MDE = MD on 400,000 / 400,000 rows (logging-only history has no misses) → untestable there.
2. Cuts: both-on h2h MDE − MD −3.8 (14.1) n 79 / −15.6 (11.5) z −1.4 n 141 / +5.9 (8.3) n 237; **pooled −2.4 (6.1) z −0.4,
   n 457**, halves −15.0 / +6.8. Lower bound −0.90 / −2.62 / −3.90 (follows the round-3 field, which had no early penalty).
**Reading as fixed: #152 is NOT confirmed out of sample** (z −0.4, cut 2 at z −1.4). Not significantly harmful either (no
z <= −2). Caveat: cut starts aren't round starts, and #152's round-2 evidence (+0.47 ± 0.11, z 4.3) is at a real round
start. MDW5 keeps warm_early_h 36 unless Luka decides otherwise; his switch-away rule (z <= −2) does not fire.
