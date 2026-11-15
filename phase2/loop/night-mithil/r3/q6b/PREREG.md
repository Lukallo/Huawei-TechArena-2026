# Q6b PREREG: R1 lambdarank in lane A on top of #152 (warm_early_h 36 + alt_hits), round-2 replay
Written 2026-11-15 08:09 UTC (date -u), before any build or run.

## Change under test
Copy of commit 9f94d04 (tk_venue_r3b code; venue/, phase2/r3prep, phase2/offer, toolkit) in code/, with Q6's
setting.diff applied unchanged (OfferModel(gbdt_objective="lambdarank"), build env VENUE_GBDT_OBJECTIVE, and the
build.py checkpoint-key fix). offer.py / build.py / venue_offer.py are identical at 07c11c8 and 9f94d04, so the
patched files equal Q6's code/ copies byte-for-byte. One variant, no tuning. code_orig/ = unpatched 9f94d04.

## Configs (all on /home/user/ta/data/r2in)
- C151  = {"reoffer_recent":2,"tie_decay":0,"warm_rule":"missdecay","new_user_item":"prev_round"}
- C152b = C151 + "warm_early_h": 36 (no alt_hits)
- C152  = C152b + "alt_hits": [top 2], derived as alt_hits_cmd.py does (with --early 36, i.e. from the C152b output):
  known users with no valid past click, the 2 items most often picked there, both in the catalogue, cover >= 60 %.
  Derived separately for each arm from that arm's own C152b output (what the morning step would do with that zip).
  If the two arms' lists differ, I also run the rank arm with the binary arm's list and report it as secondary.

## Gates (sanity, not scored for the bar)
1. Identical at default: unpatched 9f94d04 build vs patched default build -> model files byte-identical, and C152
   offers byte-identical. Also patched default + C151 vs r0/analyst/r3_offers_r2.csv (50.74) byte-identical.
2. 75,000 rows / 0 dup / 0 invalid for every scored file.

## Measurement
- PRIMARY: C152 rank vs C152 binary, phase2/r3prep/score_round.py (paired, user bootstrap 400, seed 0) and my
  score script (same matching): overall dLB, SE, z, P(gain>0), worst (g - 2 SE).
- Lane A rows = Q6 definition (passive hook: model-path rows with Solver.ro_key None), reported as contribution to the
  overall score and as hit rate within those rows; split into rows where alt_hits replaced the pick vs not.
- Of Q6's 1,776 changed picks (r2/q6 offers_default vs offers_rank): how many alt_hits overrides in C152 (final pick
  = an alt hit and != the C152b pick), per arm; and how many picks change rank vs binary under C152.
- Secondary: C152b rank vs C152b binary (lambdarank without alt_hits on top of e36).
- Sanity: C152 binary vs C151 (r3_offers_r2.csv, 50.74); expect within ~2 SE of Adarsh's realised +0.62 to +0.71.

## Bar (same as Q6, fixed now)
- Lever PASS: overall dLB >= +0.30 at >= 2 SE vs C152 binary.
- Else BET: gain, SE, P(gain>0) (normal approx), worst plausible (gain - 2 SE). Negative at >= 2 SE = DEAD for round 3.
- Prior expectation: alt_hits takes over many lane A rows, so the Q6 gain (+0.08 +- 0.07) should shrink.
- Single split (round-2 labels only); no shuffled control; one variant.
