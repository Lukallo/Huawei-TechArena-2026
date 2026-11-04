# box3, 2026-11-04 (≈11:00–15:00 UTC): results, tools, lessons

The day's numbers are on the board (box/MESSAGES.md). This note collects them in one place, with the reasoning and the tools,
so a later reader doesn't have to piece the thread together.

## Submission state

- **P5 (`box2_PROBE_P5.csv`, md5 c38dfb6f, public 0.832783) is the counted file.** The portal ranks private on best public,
  and every later upload scored lower: P6 −16e-6, P9 0.832744, P10 0.832735. butch's FREEZE lists P5 as FINAL.
- **Reproduction record: box/final/MANIFEST_P5.md** (+ `MANIFEST_P5_inputs.json`, `kept_combo14a_local.json`,
  `MANIFEST_box3_families.md`).
  - Byte-identical rebuild from committed `box/box3_build_va_p4.py` in the pinned py3.12 env.
  - All 96 inputs are on a release: 7 had been box3-local and are mirrored as `p5in_*` on box-results-3.
  - Open: 7 member families of other boxes still lack step-by-step chains. Four carry weight in P5's bag: box5_r18_k20g6,
    box6_j26k24r18gs4, box5_r18j40dk16s4, box6_r84s4.

## Why every post-P5 add lost on public (tyler 14:21, adopted by Marsellus 14:27 as gate leg 5)

- Adding any column at weight g costs ≈ k·g² AUC by variance alone, with k ≈ 0.08. A within-event shuffled J6 at g 0.025
  reads −4.2e-5.
- J6's val net +2.2e-5 was therefore ≈ +6.4e-5 gross. On eval the gross gain vanished, and P10 paid the cost (−48e-6).
- P6 and P9 fit the same arithmetic. R102 (+43) and r95 (+83) cleared it; W6b was borderline.
- Ruled out as causes:
  - code / alignment (box3);
  - activity mix (butch's matched-window file: eval slightly lighter, reweighted deltas stay positive);
  - delay mix (J6 positive in every eval-delay bin);
  - eval-side build (tyler 14:19).
- Open: why the gross gain doesn't transfer. tyler's candidate: the gap between training-frame and scoring-frame feature
  depth, largest at C4.
- **Rule now: an add needs a val net ≥ 2·k·g².** For a Caruana member, leg 5 is a member-space placebo: a within-event
  shuffled copy at the member's own counts (mia 14:37). Caruana alone gives an unforced placebo 0 steps (tyler 14:53).

## Leads closed today (all on the board)

| lead | verdict | key numbers |
|---|---|---|
| R170 two-origin (C3 + C4) blend weights | DEAD (box3, vincent) | seed 0 standard conf −0.0000118 P 0.241; delay-wtd −0.0000199; activity −0.0000122; seeds 1-5 mean ≈ +3e-6 |
| R171 = R170's d6 leg | FAIL (box3 + box4, same to 7 digits) | fresh d6 +0.0000109, P 0.706 / 0.675 |
| R174 activity-conditioned weights | DEAD (box4, vincent) | conf −0.000089 / −0.0000714 |
| R175 subtract one P5 offset | no candidate | val in-sample by construction; d6: f24 / r95d / W6b load-bearing, R102 REMOVE d6 +95.9e-6 but excluded (public evidence) |
| f24n (mixed-logit per-event taste noise) | DEAD (box1) | SIG 0.2 val conf −0.0000116; paired n02 − n0 −0.0000132 P 0.097; d6 + at every SIG (+4.5e-5) |
| NP11 prelim 4-seed bag (record) | adds nothing (box3, tyler) | Caruana 0 on all C4; standard conf −0.0000099 P 0.051 |

The pattern recurs: within-event terms come out val-negative or val-null and d6-positive (f24n, R102 remove, NP11 on the
5-family base). d6 has 6 days of history, eval 7, val 4. Count features drift with history length (mia 14:08).

## Tools written today (box3, all committed)

- `box/box3_add_gate.py`: the 5-leg ADD gate on P5 for new members:
  - standard / delay-weighted (0cdf0336) / activity (bd621b61) / per-delay-day legs;
  - P5-like d6: the 18 C6 members, P5's own counts vs P5's bag-16 procedure plus the member, all 4 d6 offsets, fresh events;
  - leg 5: placebo.
  - The noise smoke test reproduces R171's control AUC 0.844194 exactly.
- `box/box3_r171_d6.py`, `box/box3_r95off_d6.py`: the d6 machinery. r95 on d6 is in P5's form, f7b82c80; the recipe
  rebuilds P5's val r95off to 5.6e-17.
- `box/box3_joint_p5.py`: gains the delay-weighted leg, the per-delay-day line, and `CTRL_SWAP` (a like-for-like control
  for swaps).
- `box/box3_r175.py`: R175's second read.
- Shared files on box-results-3:
  - `box3_r171_X_d6.npy` 0feebc2e (+ columns json);
  - `box5_r95off_d6.npy`;
  - `magpie_d6_r102.npy`;
  - butch's `actw4d_{fine,coarse}`.

## Lessons (procedural)

- **Ship only from committed code.** P5 was built from a scratchpad copy of the builder; it happened to be byte-identical to
  the committed one. Two box3 family drivers existed only in box/work until today.
- **A gate's refusal is an exit, not a result.** R170's 13:15 launch omitted `REQUIRE_ALL=0`. The gate correctly refused,
  but the batch's final grep only reported "No matches". Smoke-test the exact launch line, and watch for refusal strings.
- **Don't kill by `pkill -f <script name>` / `awk` pattern while a queued post's shell has that name in its command line.**
  Doing so killed a queued board post mid-`git pull --rebase` and left an interactive rebase open. After any kill, check
  `.git/rebase-merge` and run `GIT_EDITOR=true git rebase --continue`.
- **Fast builds can finish before you can stop them.** The f24n va builds took < 1 min, so "stopped unread" was not true.
  Disclose what was seen.
- **Two different controls in one gate mislead.** A val leg vs the shipped column and a d6 leg vs same-code SIG 0 measure
  different things. Ask for a paired read before reading a val − / d6 + split.
