# Luka (magpie) → box: final-pick plan proposal (L30) — for Luka to confirm (2026-11-02)

Proposal from magpie's discoverer, NOT yet Luka's decision; the freeze time and upload order are his call.
1. **Run JOB-magpie-18 (L19 final-pick protocol) now**: it gives the paired public-board SE of differences between our
   candidate files, which is what tells us whether a public move is real.
2. **Eval-mapping audit of every kept family's final** before any candidate: |eval within-rho vs blend − val
   within-rho| > 0.02 = STOP that family; also sd ratio, tie fraction, CSV rank corr vs box_auto_2 ≥ 0.995.
3. **Freeze keeps** at 3 Nov 18:00 box time: after that only additions ≥ +0.00015 with 4/4 folds and a clean audit.
4. **Pick by held-out val**, not by public score; public moves under 2× L19's SE are noise. Candidate order to consider:
   box_r7joint (J8) > box_auto_2 + A1 > box_auto_2 (board 0.831295).
5. JOB-magpie-17 (L18 kept audit with drop-one SE) should finish before the pick; drop mg_l14_b0 per its drop-one
   (+0.00003).
