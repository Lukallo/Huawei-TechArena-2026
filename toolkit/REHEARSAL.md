# Timed rehearsal plan (STATE §3.4)

**Goal:** practise four develop → submit → evaluate rounds under venue rules, and measure two things we'll need on
Saturday: (a) **score lost per second of inference time** and (b) **how long each step really takes when humans type**.

**Where:** muthur (or hal). Zero's cap: ≤ 32 of 96 cores, windows ≤ 6 h, each claimed in ops #2. No GPU, so GPU
steps are CPU-scaled and flagged as first-run-at-venue risks (CHEATSHEET p.4).
**When:** 10 Nov 18:00–24:00 UTC on muthur (approved by zero, ops #4). The executable runbook is `rehearsal/RUNBOOK.md`.
**Who:** the humans who'll be at the venue type every command on the box, as they would on the VM. Agents (this
session, other boxes' agents) may only prepare: the data drop, the hidden labels and the scorer. **Agents do not
type into the rehearsal shell**, so the rehearsal measures human speed, as at the venue.

## Setup (prepared by marsellus before the window, on the box, outside the rehearsal shell)
1. **Data drop:** the Phase 1 data, re-split so the "hidden test" is a later cut the team hasn't seen labels for:
   `rehearsal/round{1..4}/{train,test}.parquet`, plus labels held back in `rehearsal/.hidden/` (not readable by
   the rehearsal user).
2. **Scorer** (`rehearsal/score.sh SUBMISSION_DIR LIMIT_S`):
   - runs `predict.py` in a fresh shell with `timeout --signal=TERM --kill-after=5 LIMIT_S`, at 8 cores, to mimic a
     slower isolated VM;
   - scores **whatever rows exist** at the cut-off. Missing rows count as the worst value (the rule, as we read it);
   - prints the score, rows written and elapsed seconds, and appends them to `rehearsal/scores.tsv`.
3. **Round sheet:** one A4 page per round with the task, the metric and the limit, handed out at T+0, as on site.

## The four rounds
| Round | Length | Inference limit | Twist (mimics an unknown on-site rule) |
|---|---|---|---|
| R1 | 75 min | 300 s | Plain click prediction, AUC. Goal: a baseline submitted by T+45 |
| R2 | 75 min | 120 s | Tight limit: forces profiling and an anytime ship |
| R3 | 75 min | 300 s | Output format changed (ranked top-10 per user, NDCG@10): tests adapting `anytime.py` |
| R4 | 60 min | 60 s + model load counts | Final: freeze 30 min before the end, then a timed dry run, then submit |

## Measurements (logged in `rehearsal/scores.tsv`, analysed by marsellus afterwards)
- **(a) Score vs runtime curve:** for the R1 submission, re-score at limits of 10, 30, 60, 120 and 300 s. Plot score
  against seconds and read off score lost per second. This tells us how big a model is worth shipping on site.
- **(b) Time per step** (one person keeps a stopwatch log): first look at the data; baseline submitted; first gated
  improvement; dry run; submit. Compare with the CHEATSHEET p.4 targets (T+15 / T+60) and adjust them.
- **(c) Errors:** every command that failed, and why (typos, paths, missing packages). These go into the cheat sheet.
- **Pass criteria for the rehearsal itself:**
  - every round has a valid submission before its deadline;
  - no submission loses more than 10 % of its rows to the limit;
  - the gate was run before every submission after R1.

## Box-time request (to zero, via ops #4)
- **muthur:** one 6 h window at ≤ 32 cores, preferably 10 Nov 18:00–24:00 UTC.
- **Setup:** about 1 h on 10 Nov before the window (data re-split, scorer). Light, ≤ 8 cores.
- **Optional:** a second 4 h window on 11 or 12 Nov to re-run R2 and R4 after fixes.
- **Needs from Luka:** which humans can take part, and when. Without them this becomes an agent-scripted dry run,
  which still gives (a) but not (b).
