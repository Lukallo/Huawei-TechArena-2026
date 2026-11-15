# Q6b RESULT: R1 lambdarank in lane A on top of #152 (e36 + alt_hits), round-2 replay (PREREG.md)
- Code: 9f94d04 copy (code/) + Q6 setting.diff (patched files byte-equal to r2/q6/code). code_orig/ = unpatched.
- Default identity: unpatched vs patched default build -> model files byte-identical; C152b and C152 offers byte-identical
  (orig_c152*.csv vs def_c152*.csv). Patched default + C151 = r0/analyst/r3_offers_r2.csv byte-identical (md5 72719fc9).
- alt_hits (alt_hits_cmd.py derivation on each arm's C152b output, 3,370 rows, cover 100 % / 96.4 %): same 2 items, order
  swapped (binary [ec17.., 80aa..], rank [80aa.., ec17..]). Rank arm with either order -> byte-identical offers.
  alt_hits rows: binary 812 (as in Luka's brief), rank 402.
- PRIMARY C152 rank vs C152 binary: 51.36 vs 51.36, dLB -0.006 (SE 0.062), z -0.10, P>0 0.46, worst -0.13.
  score_round.py: -0.01 (SE 0.06). 1,214 picks change, all on lane A rows. 75,000 / 0 dup / 0 invalid for every file.
- Lane A (764 clicked): hit 22.64 -> 22.38, -0.26 (SE 2.73), 64 wins / 66 losses. Alt-touched lane A rows (149 clicked):
  identical in both arms (both end on the same alt item). Not alt-touched (615): -0.33 (SE 3.40).
- Of Q6's 1,776 changed picks: alt_hits overrides 562 (binary arm 486, rank arm 76, never both); the other 1,214 still differ.
  Q6's +3.66 lane A gain was on rows that alt_hits now takes; what is left is a coin flip.
- Secondary C152b (e36, no alt): rank vs binary +0.083 (SE 0.072) = Q6 exactly (e36 doesn't touch lane A).
- Sanity vs #151 (50.74): C152b +0.47 (SE 0.11), C152 binary +0.62 (SE 0.12) = Adarsh's +0.62 raw realised; C152 rank +0.62 (0.14).
- Verdict: below the bar; BET with zero expected gain (-0.01 +- 0.06). Recommendation: don't ship lambdarank with #152.
