# Offer rounds: rehearsal block, 10 Nov 2026 (marketplace v2, `phase2/market/`)

What we know (FACT, organisers' webinar slides): in Phase 2, our agent and rival agents each make **one offer** to the same
listener, and the simulated user responds. There are 4 rounds: develop → submit → evaluate on new data → responses released
→ learn. "Start with a baseline. Improve quality and efficiency with each round."
What we don't know: the scoring rule, the number of rivals, the time limit and the data format. Everything in this
simulator beyond the facts above is **our assumption** (listed at the end).

Same split as `rehearsal/RUNBOOK.md`: **the muthur agent prepares and evaluates; Luka types the develop and submit steps.**
No agent types into the rehearsal shell during the block.

Paths as in the RUNBOOK: repo checkout at `~/work/nesto/huawei/tk` (branch `phase2-lead`), work dir `~/work/nesto/huawei`.

---

**Python:** every command below uses `$PY`, the venv with polars and lightgbm. Set it first, e.g.
`PY=~/work/nesto/huawei/venv312/bin/python; $PY -c "import polars, lightgbm, numpy"` (the system `python3` may lack polars).
Run agents with `--cores N` (N > 0) on `dry` and `round` if they use LightGBM.

**Lane A model as an agent:** `tk/phase2/market/agents/laneA/` (GBDT offer scorer, about 3 s per round). It imports
from the repo, so set `export TK_REPO=$PWD/tk` before copying it to `subs/`. Round 1 on synthetic seed 5: share 0.45,
against 0.29 for the best rival (recent).

**Fair play:** agents run as the same Unix user as the market, so `.hidden/` (true listener vectors, all logs) is
protected only by convention. Inputs are copied to a temp dir, so no path an agent receives points into the market folder.
Don't write agents that look for it.

## A. muthur agent

**A1. Before the block (≈15 min, ≤ 4 cores).**
```bash
cd ~/work/nesto/huawei && git -C tk pull --ff-only && git -C tk log -1 --format=%h
$PY tk/phase2/market/test_market.py --tmp /tmp/market_test        # must end "31 passed, 0 failed" (~40 s)
$PY tk/phase2/market/run_round.py init --market mk --seed 1110 --users 2000 --items 1000 --n-req 1000 \
        --limit 60 --release own                                          # the operator's market
chmod 700 mk/.hidden                                                      # the operator never opens it
md5sum mk/public/* tk/phase2/market/*.py tk/phase2/market/agents/*.py tk/phase2/market/agents/*/agent.py
```
**A2. Reference targets, before the block (≈2 min).** These are shadow markets with the **same seed**. Round 1 is exactly
paired with the operator's round 1: same users, rivals and noise. Later rounds are only roughly paired, because the
world then depends on which offers were chosen.
```bash
$PY tk/phase2/market/eval_policies.py --out refmk --seeds 1110 --workers 4 > ref_targets.txt; cat ref_targets.txt
```
Post the round-1 targets (baseline, compete(mnl), learner) to the operator's sheet. Do **not** post later rounds.

**A3. After the block.**
```bash
$PY tk/phase2/market/run_round.py status --market mk > mk_results.tsv
# our best automated agent (lane A GBDT) through all 4 rounds in a shadow market with the same seed: reference only
export TK_REPO=$PWD/tk
$PY tk/phase2/market/run_round.py init --market mkA --seed 1110 --users 2000 --items 1000 --n-req 1000 --limit 60 --release own
for r in 1 2 3 4; do $PY tk/phase2/market/run_round.py round --market mkA --round $r --sub us=tk/phase2/market/agents/laneA --cores 4; done
$PY tk/phase2/market/run_round.py status --market mkA > mkA_results.tsv
$PY tk/phase2/market/eval_policies.py --out refmk --seeds 1110 > ref_targets.txt   # cached: instant
```
**Post in the project channel:** `mk_results.tsv` and `mkA_results.tsv` (all lines), `ref_targets.txt`, the operator's stopwatch log, and **every
failure verbatim** (statuses that are not `ok`, NO_VALID_OFFERS, KILL@limit). Then release muthur.

---

## B. Operator (Luka): 2 h 30 min, one terminal (`tmux new -s offers`) plus a laptop with an AI chat

Only these may be opened: `tk/phase2/market/agents/` (templates), `tk/phase2/market/ROUNDS.md` (this sheet), `mk/public/`,
`mk/roundN/` and `mk/released/us/`. **Not** `mk/.hidden/`, and no other team's folders.

**The task, as the operator sees it.** Each round, about 1000 users each need **one** offer from you. Three rivals (count
and behaviour unknown to you) also make one offer each. Each user picks one of the offered items, or nothing. A shared
item splits the credit. Your score per round is your **share of choices**. After a round, you get back only
**your own** offers and whether the user took them.

**Contract.** `cd SUB && python agent.py --requests REQ.jsonl --history HIST.parquet --feedback FB.parquet --out OFFERS.csv`
- Output: one line `user_id,item_id` per request; a header is optional.
- Optionally add `,propensity,tag` to the line. The harness hands these back in your feedback.
- The time limit includes imports. At the limit the process is SIGKILLed, and only complete lines written before then count.
- Missing or invalid lines mean no offer for that user.

Inputs:
- `history.parquet` holds the initial data: `event_id, user_id, item_id, timestamp, clicked`, with 10 items shown per event.
- `requests.jsonl` holds the users who need an offer, each with their last 20 clicks.
- `feedback.parquet` holds your released responses: `round, request_id, user_id, item_id, response, propensity, tag`.

Commands, typed by the operator:
```bash
mkdir -p subs && cp -r tk/phase2/market/agents/baseline subs/r1 && cp tk/phase2/market/agents/offerlib.py subs/r1/   # template
$PY tk/phase2/market/run_round.py dry   --market mk --sub subs/r1                 # timed dry run on dev requests
$PY tk/phase2/market/run_round.py round --market mk --round N --sub us=subs/rN    # SUBMIT (evaluates + releases)
$PY tk/phase2/market/run_round.py round --market mk --round N --sub us=subs/rN --retry   # resubmit (max 3 per round)
```
A resubmission re-runs the **same** round against the same users, rivals and noise. The **last** run counts and feeds the
next round. Each round allows **3 submissions**. `NO_VALID_OFFERS` means nothing parsed, so fix that first.

### Round 0: 10 min. Orientation
- [ ] Look at `mk/public/market.json`, `history.parquet` (polars: `pl.read_parquet(...).describe()`) and one line of
      `mk/public/dev_requests.jsonl`.
- [ ] Copy the template to `subs/r1` and run the dry run. **Record the clock time.**

### Round 1: 35 min. Limit 60 s. "Start with a baseline"
- [ ] T+10: submit the baseline unchanged (`--sub us=subs/r1`). Write down your share and click rate.
- [ ] Then make one improvement: for example `cp -r tk/phase2/market/agents/compete subs/r1b` (plus `offerlib.py`). Pre-register
      before running: "keep iff share > baseline share". Dry run, then `--retry`.
- [ ] Before you leave the round, decide which submission counts (the last one does).

### Round 2: 35 min. Limit 60 s. Learn from your feedback
- [ ] Open `mk/released/us/r1.parquet`. Find your response rate per kind of offer, for example whether you re-offered
      the user's last click or offered something new. If your agent wrote tags, use the `tag` column.
- [ ] Choose: keep your policy, or switch to `agents/learner` (it explores in rounds 1–2 and logs propensities). Submit by T+20.
- [ ] Question to answer on paper: your feedback says "not chosen". Was the user's choice "nothing", or "a rival's
      item"? You can't tell with `release=own`. What would you need?

### Round 3: 30 min. Limit **20 s**. Efficiency round
- [ ] Time your agent first: run a dry run with `--limit 20`. Ship only what finishes in ≤ 0.7 × 20 s.
- [ ] The market was initialised with 60 s, so add `--limit 20` to the round command (and to the dry run).
- [ ] Submit by T+15. Then make one gated change at most.

### Round 4: 30 min. Limit **10 s, including imports**. Freeze
- [ ] Freeze at T+15: after that, only a timed dry run and the final submission.
- [ ] The round command carries `--limit 10`.

**Debrief, 10 min.** For each round, note the time to first valid submission, your share against the round-1 targets,
the errors you hit, and what the feedback taught you. Post this to the project channel for the CHEATSHEET.

---

## C. Local results, for orientation and not as targets (eval_policies.py, verified 9 Nov 2026)

Settings: 2000 users, 1000 items, 1000 requests per round, rivals popular, recent and coclick, `release=own`, limit 60 s,
everything through the subprocess contract. The table shows our expected choice share per round (the sum of MNL
probabilities with split credit, divided by expected choices), averaged over seeds 0–5 with [min..max]. Each policy plays
alone against the 3 rivals.

| policy | round 1 | round 2 | round 3 | round 4 | mean |
|---|---|---|---|---|---|
| (a) baseline: last click, else popular | 0.297 | 0.321 | 0.340 | 0.350 | 0.327 |
| greedy (model score, λ=0) | 0.386 | 0.351 | 0.335 | 0.326 | 0.350 |
| (b) compete: penalty λ=0.5 | 0.387 | 0.351 | 0.336 | 0.329 | 0.351 |
| (b') compete: MNL expected credit | 0.388 | 0.352 | 0.336 | 0.326 | 0.350 |
| (c) learner: IPS bandit over rules | 0.379 | 0.356 | 0.349 | 0.347 | **0.358** |

Pre-registered tests (scratch `prereg.txt`):
- **H1: the penalty helps, λ=0.5 vs λ=0 (3/3 seeds).** FAIL on select seeds 0–2 (+0.0015, +0.0022, −0.0014). On seeds 3–5 it
  is +0.002 to +0.003. Read this as at most ≈ +0.2 points, inside the noise.
- **H4: MNL expected credit beats the penalty, confirm seeds 3–5.** FAIL (+0.0007, −0.0006, −0.0025).
- **H5: learner beats compete in rounds 3–4 (≥ 2/3 confirm seeds).** PASS (+0.041, +0.014, 0.000). Against the
  baseline in rounds 3–4 it is mixed (+0.013, −0.005, −0.014). Over all 4 rounds the learner beats the baseline on 6/6 seeds
  (+0.021 to +0.039).

What the simulation shows (the mechanism, not a number to transfer):
- The model wins round 1 by about 9 points. It then decays, because a user's last choice comes back as a strong item
  that the "recent" rival re-offers.
- The re-offer baseline rises instead.
- Avoiding rivals' items barely matters here: only about 5% of our offers coincide with a rival's.
- Learning from released responses (which rule worked, which user rejected what) is where the late-round gain came from.

### C2. Scenario sweep v3 (marsellus/market-v3, 9 Nov; `sweep.py`, rules pre-registered in `SWEEP_PREREG.md`)

The sweep covers 21 worlds: generator β/γ/c0 at ±50%, popularity-bias, novelty-seeking, short (2 d) and long (14 d)
histories, cold-start 20/50%, H3 bots (popular/topscore/coclick), H2 clones (lane A copies: clone1+clone2, twin+clone,
clone+recent+popular, clones in a v3 world), release=all, typed responses, and all v3 dynamics together. Policies:
13 for the select half, the 9 lane-A/baseline ones for the confirm half. Grid: 1500 users, 600 items, 600 requests per
round, 4 rounds. Select seeds 0–2, confirm seeds 3–5. Everything is paired. Full tables are in `sweep_results/`.

Share is averaged over 4 rounds. Median and worst are taken over the 21 worlds; the pooled column is post hoc.
| policy | median (select / confirm / pooled) | worst regret, pooled (world) | worst world | vs baseline, worst |
|---|---|---|---|---|
| **learner** (stateless, lane A arms, ε 0.1 in r1–2) | 0.394 / 0.401 / 0.396 | −0.041 (h2_twin) | beta_lo 0.301 | −0.002 |
| laneA_mask (lane A best, minus items rejected or skipped by the user) | 0.394 / 0.403 / 0.399 | −0.043 (h2_twin) | beta_lo 0.302 | −0.003 |
| laneA (lane A best) | 0.391 / 0.397 / 0.394 | −0.084 (h2_twin) | beta_lo 0.296 | −0.044 |
| laneA_pen.5 (heuristic rival penalty) | 0.390 / 0.387 / 0.391 | −0.049 (h2_twin) | beta_lo 0.297 | −0.030 |
| laneA_mnlclone (keep best unless a clone makes 2nd/3rd worth more) | 0.382 / 0.378 / 0.380 | −0.039 (popbias) | beta_lo 0.296 | −0.008 |
| laneA_2nd | 0.378 / 0.376 / 0.376 | −0.069 (popbias) | beta_lo 0.296 | −0.009 |
| compete_mnl / greedy (offerlib, v2) | 0.358 / – / – | −0.29 (c0_hi) | **c0_hi 0.072** | −0.26 |
| baseline (re-offer last click) | 0.324 / 0.320 / 0.322 | −0.170 (novelty) | novelty 0.228 | 0 |

- **Decision.** The pre-registered rule picked `laneA_mnlclone` on the select seeds and `learner` on the confirm
  seeds. **That flip is noise.** It comes from one eligibility cell, laneA_mask − baseline in h2_twin, which was
  −0.059 / +0.018 / −0.021 per select seed (SE ≈ 0.023). The −0.010 threshold sits inside that noise. Pooled over 6
  seeds (post hoc), the rule picks `learner`, with `laneA_mask` tied.
  **Primary default: `laneA_mask`** (lane A's best item, after masking items this user rejected or skipped from us
  before). This changed after the 9 Nov review. In every sweep the learner **never switched arms**: ε 0.10 over 5 arms
  gives ~12 rows per arm per round, below its min_n 30, so its arm probabilities stay 0.92 → 0.92 → 1.0 → 1.0 on the
  prior. Its results are laneA_mask plus exploration noise. **The learner = laneA_mask + exploration, with untested
  learning.**
  *Learning check* (pre-registered, part 4; `sweep_results/part4_learning_check.md`). At 1000 requests, over 23 worlds
  and 3 seeds, four learner variants were tried: as is, min_n 10, 2 arms best-vs-mnlclone with ε 0.2, and 2 arms
  best-vs-recent with ε 0.2. None beats laneA_mask: median difference −0.0006 to −0.0026, worst −0.007 to −0.014. The
  only significant wins are +0.001 / +0.003 (best-vs-mnlclone in h2_clones / h2_twin). The plain learner now does
  switch in 14 of 69 runs (rounds 3–4), but the switches do not pay.
  The table above predates the hist_days fix (review item 4). Re-run: hist_long moves by ≤ 0.005 (laneA_mask 0.481 →
  0.476) and hist_short is unchanged. The re-run numbers are in `sweep_results/part3_*`.
- **Clone rivals (red-team item 2).** Our best item collides with a lane A clone 70–77% of the time (different seed or
  features) and 100% with an exact twin. Confirmed on both halves (6/6 seeds, ≥ 2 SE): masking (learner, laneA_mask)
  beats laneA in all 4 clone worlds (+0.012..+0.042). 2nd-best and mnlclone beat laneA only against a **twin**
  (+0.083) and in the v3 clone world (+0.027). Against plain clones they did not confirm (seeds 3–5: −0.005..+0.021).
  The heuristic penalty only helps against the twin. Without clones, 2nd-best and mnlclone cost 0.015–0.03 in every
  world.
- **Switch rule.** If release=all (or any per-offer sign of who won) shows rivals offering our best item for ≥ 90% of
  users, i.e. a twin, switch to `laneA_mnlclone` (+0.04 over laneA_mask against a twin on 6/6 seeds). With release=own
  under split credit, collisions are **invisible**: a split choice still comes back as response = 1. So do not switch
  on own-feedback alone.
- **Extension grids** (seeds 0–2, 1000/400/400; `sweep_results/ext_C_s012.md`, `ext_B_s012.md`).
  *Grid C: user model U1–U4 × {bots, clones} × collision rule {split, first-listed, nobody, fastest}.*
  - Against bots, laneA_mask/learner are best in every user model and every rule (U1 0.36, U2 0.49, U3 0.43, U4 0.36).
  - Against clones under split or first-listed, laneA_mask/learner are also best.
  - Against clones under **nobody-wins**, a model that is NOT a clone wins: compete_mnl 0.20–0.31, L1/2nd 0.17–0.27,
    laneA_mask 0.16–0.18. compete_mnl collapses under nobody-wins with bots (0.07) because it is a near-twin of the
    `topscore` bot (87% collision).
  - Against clones under **fastest-wins**, the 0.1 s re-offer baseline takes the ties from the 2 s clones (0.56–0.69).
    That result is set entirely by our nominal latencies.
  - The rule over C picks baseline. Every strong policy loses more than 0.010 to baseline in a clone + fastest cell.
  - Deterministic users (U2/U3) punish not-best offers: 2nd-best, L1 and penalty lose 0.1–0.2.
  *Grid B mechanics (paired, 3/3 seeds).*
  - Re-offering the recent favourite loses to lane A by 0.026–0.042 under offer fatigue, click fatigue, novelty and
    crowding.
  - The future-value term HURTS: fv 1.0 costs −0.08..−0.17, fv 0.3 costs −0.03..−0.07.
  - The value-weighted objective gains +0.176 when items carry values.
  - Against adaptive clones, L1 and 2nd-best ≈ 0 and the learner gains +0.008.
  - The rule over B picks laneA_mask.
- **Part 3** (`SWEEP_PREREG.md` part 3; `sweep_results/part3_*`).
  - *Offerlib fix.* `offerlib.Model._fit` (plain Newton) diverged to weights of ~1e6 in c0_hi and beta_lo. Every user
    got the same 2–4 items, and greedy's solo choice fell to 0.05 vs 0.20 for re-offer-last. With step halving, base
    weights are unchanged, and c0_hi / beta_lo compete reaches 0.347 / 0.311 (laneA 0.357 / 0.299): **fixed**.
  - *KuaiRand-like worlds* (β 2, c0 2.5, γ 0.3 or 1.5; 50% of events clicked). Offerlib policies sit +0.02..+0.04
    ABOVE baseline: the real-KuaiRand collapse is **not reproduced**. Check on muthur whether the real run's fit
    diverged: `grep -h "compete: mode" .../us.log` (|w| > 100 means the bug). Otherwise the cause is in the fitted
    world or the data, not in this bug.
  - *Recent-first* (offer the best of the last 3 clicks unless lane A's top beats it by a relative margin
    m ∈ {0.05, 0.2, 0.5}). The rule picked recentfirst.2 on select, again only through the h2_twin eligibility cell,
    and learner on confirm, so it is **not adopted** (pre-registered: it must win both halves). Its median regret is
    −0.015 / −0.024, and it is worst in novelty (−0.07..−0.10).
- **Deviation from the pre-registration** (declared in `SWEEP_PREREG.md`, deviation note of 9 Nov ~15:30). Part 2
  rule 1 (C ∪ B vs part 1 disagree → the policy eligible in both) was never applied. As written it picks `baseline`,
  which is always eligible because it is compared with itself. Instead, the C-grid cells "clones + fastest wins" and
  "clones + nobody wins" are treated as **switch-rule conditions** (format rules, learnt at the Challenge
  Introduction), **not default gates**.
- **Final recommendation.** Default = **`laneA_mask`**. The stateless learner (`agents/stateless`: laneA_mask + ε 0.10
  exploration in rounds 1–2 + a hashed, rebuildable log) is an option only if we want exploration data. Its learning is
  untested and did not help in the part-4 check. Switch rules:
  1. If the organisers say identical offers earn **nobody** anything, or (release=all) rivals offer our best item for
     ≥ 90% of users (a twin), switch to a differentiated pick: laneA_mnlclone (+0.04 against a twin) or a non-lane-A model.
  2. If the **fastest** answer wins ties, ship the cheapest valid offer first and upgrade only if time allows.
  3. If items carry values, use the value-weighted objective (`pick_weighted`).
  4. Never add the future-value bonus.
  With release=own and split credit, a collision is invisible, so rules 1–2 need the format answer from the Challenge
  Introduction.
- **Re-run on the real converted worlds (muthur).** Wall time is not measured here: muthur's earlier eval_policies run
  ×2 is a fair guess (more policies, plus lane A fits on up to 20k items). Use ≤ 16 workers: the offerlib item-item
  matrix is dense, ~1.6 GB at 20k items.
  ```bash
  cd ~/work/nesto/huawei && git -C tk fetch origin && git -C tk checkout marsellus/market-v3 && git -C tk pull --ff-only
  export TK_REPO=$PWD/tk
  for d in movielens kuairand yambda; do
    N_THREADS=1 $PY tk/phase2/market/eval_policies.py --out real_eval/$d --from-synth public_conv/$d --seeds 0,1,2 \
      --workers 16 --threads 1 --n-req 1000 --policies "baseline,greedy(lam=0),compete(lam=0.5),compete(mnl),learner,laneA,laneA_2nd,stateless" \
      > real_eval_$d.txt 2>&1
    N_THREADS=1 $PY tk/phase2/market/sweep.py --out real_sweep/$d --from-synth public_conv/$d --grid R --seeds 0,1,2 \
      --worlds base,h3_bots,h2_clones,h2_twin,release_all,v3_typed --workers 16 --threads 1 --n-req 1000 \
      > real_sweep_$d.log 2>&1
  done
  grep -h "compete: mode" real_eval/kuairand/*/round*/us.log | head   # fitted weights; |w| > 100 = old divergence
  md5sum real_eval_*.txt real_sweep/*/SWEEP.md real_sweep/*/rows.parquet
  ```
- **Full sweep on muthur** (48 cores, leave 2 free). All 3 grids at 2000 users, 1000 items, 1000 requests, seeds 0–5.
  Measured here: one full-size job (13 policies × 4 rounds) takes 42 s with bot rivals and 65 s with clones, on 1 thread.
  Adaptive-clone jobs (grid B) refit every round: estimate ≤ 6 min. Estimate ≈ 4 min (v3, 126 jobs) + 6 min (C, 192)
  + 7 min (B, 42) + 2 min (R adds 2 kuai worlds and 3 policies to v3) ≈ **20 min wall, 30 min budget**, < 1 GB RAM per worker. Finished jobs are cached and re-runs
  resume. Output: `~/work/nesto/huawei/sweep_full/<grid>/SWEEP.md` + `rows.parquet`. `--threads N` now sets N_THREADS, OMP,
  MKL, OPENBLAS, POLARS_MAX_THREADS, RAYON_NUM_THREADS and _RJEM_MALLOC_CONF=background_thread:false before polars is
  imported (`threadcap.py`; muthur 9 Nov saw
  134 threads per worker without the polars/rayon caps). No manual exports are needed.
  ```bash
  cd ~/work/nesto/huawei && git -C tk fetch origin && git -C tk checkout marsellus/market-v3 && git -C tk pull --ff-only
  for g in R C B; do N_THREADS=1 $PY tk/phase2/market/sweep.py --out sweep_full/$g --grid $g --seeds 0,1,2,3,4,5 \
      --workers 46 --threads 1 --users 2000 --items 1000 --n-req 1000 > sweep_full_$g.log 2>&1; done
  md5sum sweep_full/*/rows.parquet sweep_full/*/SWEEP.md
  ```
- **Bugs found.** (1) Lane A (`OfferModel.fit`) crashes on a history of ≤ 3 days. It is patched in `lanea_lib.fit`, but
  the GBDT then early-stops very early (best_iter 1 in my 800-user check, 14 at sweep size per the review); fix it at the source in `phase2/offer`. (2) offerlib-based agents (greedy/compete, the v2
  operator templates) collapsed in c0_hi (0.07 vs 0.36 for lane A) and beta_lo (0.17 vs 0.30) [FIXED in part 3: Newton step halving]; still not a
  default. (3) `offerlib.Model` is slightly nondeterministic (an unstable sort on (user, timestamp) ties: 1 cell in 52
  differed by 0.0002 on a rerun).

### C3. Full credit to duplicates, conditional on a click (13 Nov; `sweep.py --grid F`, SWEEP_PREREG.md part 5)

FACTS (organisers' Phase 2 instructions, 13 Nov): score = 100 × mean over rows of P(our item chosen | a click on the
pooled slate of all teams' valid items); every team offering the chosen item gets full credit; release = all.
Sim: `collision="full"` (`run_round.py init --collision full`) and the expected metric `cond_share` (results.tsv and
sweep rows). 12 worlds, all full credit + release=all: U1–U4 × {bots popular/topscore/coclick, clones clone1/clone2},
U1 twin (clone0+clone1), U1 crowd (5 rivals: 3 bots + 2 clones), U1 bots/clones with new items 5%/round + drift 0.2.
1500 users, 600 items, 600 requests/round, 4 rounds; select seeds 0–2, confirm 3–5, paired. 72 jobs, 18 min on 4 cores.
Full tables: `sweep_results/F_fullcredit_s0-5.md` (rows.parquet md5 975ae005…, kept in scratch, not committed).

| policy | median select / confirm | worst select / confirm (world) | R1 eligible (never < laneA − 2 SE) |
|---|---|---|---|
| laneA (greedy, λ=0) | 0.463 / 0.481 | 0.359 / 0.395 (U3_bots) | yes / yes |
| laneA_mask | **0.492 / 0.533** | 0.393 / 0.426 (U1_crowd) | **NO / NO** (twin −0.093, clones −0.04) |
| laneA_maskx *(5b, exploratory)* | 0.472 / 0.502 | **0.411 / 0.438** | never below laneA in any world |
| recentfirst.05 | 0.459 / 0.489 | 0.366 / 0.397 | yes / no |
| recentfirst.2 / .5 | 0.450 / 0.474, 0.444 / 0.464 | 0.38 | no |
| laneA_mnlfull *(exploratory)* | 0.464 / 0.491 | 0.399 / 0.404 | (twin −0.16) |
| laneA_mnlclone / laneA_2nd | 0.444 / 0.431, 0.442 / 0.427 | 0.32 / 0.27 (U2_clones) | no |
| baseline (re-offer last) | 0.421 / 0.445 | 0.362 / 0.364 | no |
| greedy / compete.5 / compete1 / compete_mnl | 0.37–0.41 | 0.19–0.22 (U2_clones) | no |

- **R1 (pre-registered): select picks laneA, confirm picks laneA → laneA.** Every other registered policy loses
  more than 2 SE to laneA in some world. R2 (mask vs laneA, D = median over worlds of mask − laneA) gave +0.002 /
  −0.005, a sign flip, so its tie clause said "keep mask". The two rules disagree; R1 is the rule we were given and
  mask fails it by 10–30 SE in the clone worlds, so **laneA_mask is no longer the safe default**.
- **Why.** laneA_mask − laneA per world (select; confirm the same sign): +0.05..+0.10 for deterministic users
  (U2/U3: a rejected item is truly bad), ≈ 0 for U1/U4 with bots, but −0.04 (clones), −0.013 (crowd) and −0.093 (twin).
  Under full credit a clone's copy of our item costs nothing; masking moves us off an item that stays in the pooled
  slate anyway, and our substitute only adds to the denominator.
- **Part 5b (pre-registered after part 5, before running): `laneA_maskx`** = mask a rejected item only if no rival
  ever offered it to that user (needs release=all rows). Paired vs laneA it is ≥ 0 in all 12 worlds on both halves
  (+0.003..+0.063; twin exactly 0, as nothing is masked), eligible on both halves, median above laneA on both:
  **5b PASS.** It is in `sweep.py` only, not in an agent. Recommendation for Luka: default = laneA_maskx if the
  agent change can be made and tested today, else plain **laneA**. Not laneA_mask.
- **Surprise: herding pays.** Against bots with U1/U4 users, compete_mnl scores 0.58–0.60 vs laneA 0.47: it nearly
  copies the `topscore` bot, and a duplicate SHRINKS the pooled slate (fewer distinct items), so P(ours | click)
  rises. Against clones the same policy collapses (0.20–0.40). Copying a predictable strong rival is now a real
  lever; with release=all we see last round's rival offers per user. Not tested as a policy here.
- Old metric for comparison: exp_share (credit / expected choices) ranks laneA ≈ laneA_mask (0.605 / 0.605 select).
  cond_share ≠ exp_share mainly because full credit counts a shared item for every offerer.

## D. Design choices made in this simulator (assumptions; change them if the venue says otherwise)

- **Release = own by default.** You get only your offers and whether they were chosen; a split credit and "nothing vs a
  rival" are not visible. `--release all` at init reveals every agent's offers (labelled) and the chosen item.
- **One request per user per round.** Each request carries the user's last 20 clicks, including market choices made
  by any agent, as Phase 1 events did. The batch is offline: the agent answers every request in one run.
- **Choice set = the distinct offered items.** The listener is the Phase 1 MNL (β 4.7, γ 0.3 re-click bonus over the
  last 20 clicks, no-choice c ~ N(2.8, 0.6²)). There is no position effect. Duplicate offers split the credit equally.
- **Common random numbers.** Gumbel noise is a hash of (seed, round, user, item). Retries and the shadow markets are
  paired comparisons.
- **Rivals** (`rivals.py`) are stochastic and seeded:
  - popular: raw click counts, so exposure-confounded;
  - recent: re-offers the user's last click;
  - coclick: item-item neighbours of the user's clicks.
  Rivals see the same files as we do.
- **Exposure correction.** History events are popularity-sampled slates of 10. Our scorer uses clicks / impressions per
  item, which is the IPS estimate under the logged exposure. In this generator, items have no intrinsic quality, so the
  fitted CTR weight is about 0, which is correct.
- **Harness guarantees.**
  - SIGKILL at the limit; the limit includes imports.
  - Complete lines only.
  - Unknown users, off-catalogue items, duplicates and unparsable lines count as invalid, and invalid means no offer.
  - Processes the agent started, including setsid'd children, are killed by their environment token (`rehearsal/score.py`
    logic).
  - Rounds run strictly in order, and only the latest round can be retried.

### D2. v3 options (marsellus/market-v3, 9 Nov). All are off by default, and off is v2 bit for bit
This was verified against `origin/main`: identical results.tsv, released files and hidden logs for release own and all.
Parameters are in the `sim.py` docstring. Set them with `run_round.py init` flags or `init_market(..., v3=...)`.

| option | flag | what it does (OUR ASSUMPTION about the webinar's words) |
|---|---|---|
| typed responses | `--typed` `--skip-base 0.25` `--skip-slope 3` | A chosen item is a **skip** with p = skip_base·2σ(−slope·u·v), so poor matches get skipped. Otherwise it is a **replay** if it is in the user's last 20 clicks, else a **play**. A skip earns no credit and does not enter the history. Feedback gets an `event` column, and `response` = 1 only for play/replay |
| new items | `--new-items K` `--new-boost B` | K new items (random tastes, no history) enter at the start of every round. `catalogue.parquet` (item_id, first_round) is copied next to the agent's history. B = utility bonus of an item in its first round |
| taste drift | `--drift D` | Each round, u ← normalise(u + D·N(0, I/8)) |
| item fatigue | `--fatigue F` | Utility −F × (times the item is in the user's last 20 clicks) |
| sessions | `--session-len S` | The user sees the same offers S times in a row. Each step's choice enters the history (re-click bonus and fatigue apply), the noise is fresh, and credit is summed over steps. Feedback gets a `step` column |
| popularity bias | `--pop-w W` | Item quality W·z(log-popularity) is added to utility in history AND market (in v2, popularity is exposure only) |
| cold users | `--cold-frac C` | A share C of users have no warm-up or history clicks, and exactly C of each round's requests come from them |
| history length | `--hist-days N` | Days of released history (default 7) |
| H3 rivals | `--rivals popular,topscore,coclick` | `topscore`: offerlib.Model greedy argmax |
| H2 rivals | `--rivals clone1,clone2` | Lane A's GBDT with another seed and feature subset (`agents/lanea_lib.py` CLONES). `clone0` is an exact twin of our lane A |

Every v3 draw is counter-based or seeded by (seed, round), so retries and the sweep stay paired.

**Stateless learner** (`agents/stateless/`, red-team item 3). The venue will not echo our propensity/tag columns. So the
arm (offer rule) for a user in round r is a fixed function of hash(salt, r, user) and the round's arm probabilities.
Those probabilities are a deterministic function of the released rows of earlier rounds. Round-(r+1) code rebuilds every
past arm and propensity from the released file alone (`slearn.replay`), using the columns `round`, `user_id`, `response`
and `agent`. FREEZE its knobs (config.json) before round 1. The replay must run the same code and knobs.
It runs on top of lane A: arms are best, 2nd-best, penalty, recent, and MNL-vs-clone. ε = 0.10 in rounds 1–2, then
exploitation with a switch only on a gain > 1 SE. Items the user rejected or skipped from us are masked.
Tested: `test_market.py` sections 8–10 rebuild rounds 1..r−1 exactly with the propensity/tag columns dropped.

Limitations:
- This is not the venue's listener. The numbers in section C will not transfer; only the mechanisms might.
- The scorer is a cheap co-click model. Lane A's GBDT plugs in through `offerlib.Model.score` (INTERFACE signature).
- The dense item-item matrix limits the scorer to about 20k items.
- The submission runs as the same Unix user, so `chmod` on `.hidden/` is a convention, not isolation.
- Propensity/tag echo-back is our harness feature. At the venue, persist logs inside the submission (if allowed) or recompute.
