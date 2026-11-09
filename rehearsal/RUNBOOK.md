# Rehearsal v2 (supersedes the 4-click-round plan below): muthur, 10 Nov 18:00–24:00 UTC

**Why v2:** the organisers' webinar (slides 6 and 8) defines Phase 2 as one offer per agent to a simulated listener,
with 4 develop → submit → evaluate → release rounds. The rehearsal now practises that format, and keeps two click
rounds for human speed and the time limit.

| UTC | Block | Who | Where |
|---|---|---|---|
| ≤ 17:30 | Setup: click rounds (A1, A2 below) and offer market (ROUNDS.md A1, A2) | muthur agent | this file §A, `phase2/market/ROUNDS.md` §A |
| 18:00–19:15 | Click round 1 (limit 300 s) | Luka | this file §B, Round 1 |
| 19:15–20:30 | Click round 2 (limit 120 s) | Luka | this file §B, Round 2 |
| 20:30–23:00 | **Offer block, rounds 0–4** | Luka | `phase2/market/ROUNDS.md` §B |
| 23:00–24:00 | Measurements: runtime curve, distill kill test (this file A3); lane A shadow market (ROUNDS.md A3) | muthur agent | |

**Dropped:** click rounds 3 and 4 (the offer block covers format changes and tight limits). **Code:** branch `phase2-lead`
at the commit given in the ops #4 job post. **Python:** `PY=~/work/nesto/huawei/venv312/bin/python` throughout
(replace `python3` below with `$PY`). Release muthur in ops #2 when done.

---

# Rehearsal runbook: muthur, 10 Nov 18:00–24:00 UTC (≤ 32 cores; claimed in ops #2)

Two parts with a hard line between them:
- **A. Setup and measurements:** done by the **muthur agent** before 18:00 and after 23:00. Allowed: muthur is not the venue VM.
- **B. Rounds:** typed by **humans only** (Luka alone is fine). No agent types into the rehearsal shell during
  18:00–23:00. AI chat on laptops is allowed, exactly as at the venue.

Code: Huawei-TechArena-2026 branch `phase2-lead` (`toolkit/`, `rehearsal/`). Python 3.12 with numpy, polars, lightgbm
(xgboost and torch optional).

---

## A. Agent part (muthur)

**A1. Setup, by 17:30 UTC.** About 30 minutes, ≤ 8 cores.
```bash
cd ~/work/nesto/huawei && git -C tk pull --ff-only && git -C tk log -1 --format=%h
python3 tk/toolkit/test_anytime.py && python3 tk/toolkit/test_valid.py            # must all PASS
python3 tk/rehearsal/make_rounds.py --train <PHASE1_TRAIN_CSV> --out ~/work/nesto/huawei/rdata --sample-users 0.25
chmod 700 ~/work/nesto/huawei/rdata/.hidden                                       # the operator never opens it
```
- `<PHASE1_TRAIN_CSV>` is the labelled Phase 1 `train.csv` (official format). Post its path and md5.
- `--sample-users 0.25` keeps one round's training under ~10 minutes for a single operator. If the
  `train_baseline.py` timing in A2 goes over 10 minutes, rebuild with 0.15.

**A2. Reference runs, before 18:00.** These give the targets the humans aim at.
```bash
cd ~/work/nesto/huawei
for r in 1 2 4; do /usr/bin/time -v python3 tk/rehearsal/example_submission/train_baseline.py \
    --train rdata/.hidden/rounds/round$r/train.csv --out subs/ref$r --student 2>&1 | tail -30 > subs/ref$r.log; done
python3 tk/rehearsal/example_submission/train_baseline.py --train rdata/.hidden/rounds/round3/train.csv --out subs/ref3
python3 tk/rehearsal/score.py subs/ref1 --round 1 --data rdata --tag ref
python3 tk/rehearsal/score.py subs/ref3 --round 3 --data rdata --tag ref     # score.py sets OUT_FORMAT per round
```

**A3. Measurements, from 23:00.** Agent-scripted. They need nobody at the keyboard.
```bash
# (a) score vs runtime: the reference submission cut at different limits (SIGKILL at the limit)
python3 tk/rehearsal/score.py subs/ref1 --round 1 --data rdata --curve 2,5,10,20,40,80,160,300 --cores 8 --tag curve
# (b) distilled stage 0 kill test (pre-registered: KEEP iff AUC gap <= 0.002 AND >= 10x faster)
python3 tk/rehearsal/distill_test.py --data rdata --round 1
python3 tk/rehearsal/distill_test.py --data rdata --round 2
```

**Post in ops #4:**
- `rdata/rounds.json`;
- `rdata/scores.tsv`, all lines;
- both `distill_round*.json` files, with their VERDICT lines;
- peak RSS and wall time from `subs/ref*.log`;
- **every failure verbatim.**

Then release muthur in ops #2.

---

## B. Human part (18:00–23:00). Round sheets: hand out one at a time, start the stopwatch

Setup for the operator: one terminal on muthur in `tmux new -s reh`, one laptop with an AI chat.
Only these are allowed: `tk/toolkit/CHEATSHEET.md`, `tk/rehearsal/example_submission/` (the template) and the data folder
of the current round, `rdata/roundN/`. **Not** `rdata/.hidden/` (later rounds' train files contain earlier rounds' answers),
and not `rdata/scores.tsv` until a round is over.

**Hand-out** (operator types it at T+0 of each round; it copies only that round out of `.hidden/`):
```bash
python3 tk/rehearsal/make_rounds.py --out rdata --release N
```

**Score a submission** (the "submit" button of the rehearsal, typed by the operator):
```bash
python3 tk/rehearsal/score.py SUBDIR --round N --data rdata --tag rN-try1
```
Each round allows **3 submissions**; the last one counts. A status of `NO_VALID_ROWS` means nothing in your output
parsed (wrong format, wrong columns, crash): fix it before anything else.

### Round 1: 75 min. Limit 300 s. Metric AUC. Output `rowid,predicted_probability`
Task: predict the click probability of every row of `rdata/round1/test.csv`.
- [ ] T+10: data looked at (`python3 -m toolkit.load rdata/round1`, run from `tk/`)
- [ ] T+30: baseline trained (`train_baseline.py`) and **submitted**
- [ ] then: one improvement, gated with `toolkit.valid.gate` (pre-register first!)
- Stopwatch log: write the clock time at each checkbox.

### Round 2: 75 min. Limit **120 s**. Same task on `round2`
- [ ] First thing: profile your stages (`anytime.profile_stages` + `budget_table`) on `round2/test.csv`
- [ ] Ship only what fits in 0.7 × 120 s. Run a timed dry run before submitting.

### Round 3: 75 min. Limit 300 s. **New output format**: `event_id,item_ids` (best first, space-separated). Metric NDCG@10
- [ ] Adapt the template (hint: `OUT_FORMAT=event_ranked`, or write it yourself)
- [ ] First valid submission by T+30

### Round 4: 60 min. Limit **60 s, including model load**. AUC on each user's first event over the **last 2 days**
- [ ] Note the selection change (a 2-day test window; training ends a day earlier). Does your validation still mimic the test?
- [ ] Freeze at T+30: only gated changes after that. Timed dry run, then final submission.

**Debrief (15 min, 23:00):** per round, the time to first valid submission, the best score, the errors hit. Post to
ops #4 for marsellus to fold into CHEATSHEET p.3–4.
