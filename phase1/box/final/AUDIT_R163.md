# R163 (box1 K24 member, 24-h vs 12-h frames): leak / build audit (mia, 4 Nov ~04:55 UTC; report only)

Scope: box/box1_r163_member.py, box/drivers/r163_d6.sh, and the pipeline.py paths they use (claude-dev). Complements oldboy's
checklist (loop-oldboy@4f99987).

## Member script: CLEAN
- Trains on the cache's Xtr / ytr (training frames) and predicts Xva with **fixed rounds** (n 1500 / 1200, :7, :13).
  No early stopping and no epoch / round picked on val.
- Backbone init = logit of the **postU_pclick feature column** (:10), a label-free posterior computed per cut.
  Output = raw + init (:14), the same on every side.

## d6 forward caches (pipeline.py val, VAL_DAY=6, CACHE_ONLY): CLEAN for arm 1
- **No d6 test event can enter training:** `end = T0 + VAL_DAY·DAY = C6` (pipeline.py:841). Targets per cut =
  `train_events(c, end)` = first events in [c, end), and with TARGETS=all only events in [c, **min(c + STEP, end)**)
  (:723-730). That's oldboy's `end = min(c + 7 d, VAL_CUT)` requirement, already enforced for arm 1.
- **Scored rows = `first_events(C6, C7)`** (:843) = each user's first event in [C6, C7), which is box5_d6_rows by
  definition. Suggest one assert in the gate: Rva (as train row indices) == box5_d6_rows (set + order) before reading.
- **12-h cuts (STEP_H=12, FLOOR_VEC=1):** the cut-dependent disk caches are floored to the previous midnight ≤ c:
  - sphfit (:345-346), ft (:660-661) and mf (:702, always floored).
  - Posterior / joint / postU features (POST_FIT, JOINT) are computed in memory per exact c, so no stale-file reuse.
  - slateG is cached per exact c and n (:553); its "tr" part uses slates < c only.
- **slateG "_all"** (:547-548) adds the scored rows' own slates + all eval slates. Those are impressions, not labels:
  transductive by design (as in P5's K24 members), so it's symmetric.
- **Not a leak, worth knowing:** HIST_CUT is not set (r163_d6.sh BASE), so training rows' own histories can include
  clicks between their block cut and their event (R82). Scored rows are users' first events after the cut, so their
  histories end before it. That's the same train/score mismatch as the production K24 lineage; it affects both step
  sizes equally.

## Arm 2 (target window 0-7 days): final-only, as box1 says
It can't be gated on val. In final mode end = CUT (C7) and no eval labels exist, so there's no eval-label leak. But an
ungated variant shouldn't ship under PREREG_R157 (no val + d6 read is possible).

## Verdict
Arm 1 is eligible to be read under the pre-registered two-period rule (PREREG_R157: val SWAP-proxy on P7 + d6 forward
read, both > 0 with P ≥ 0.85), once the Rva == box5_d6_rows assert is in.
