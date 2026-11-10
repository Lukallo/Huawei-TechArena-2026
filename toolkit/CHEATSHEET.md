# Phase 2 cheat sheets (print these four pages; page 3 takes two sheets)

Sources: `coord/STATE_PHASE2.md` (organisers' email of 2026-11-06, Phase 1 measurements), ops `standards/EXPERIMENTS.md`,
ops `lessons/2026-11-huawei-techarena.md`. **UNVERIFIED** marks things we have not confirmed.

---

## Page 1: Venue rules and simulator facts

**Rules (organisers' email).** Breaking these can disqualify us.
- **No autonomous agent touches the VM.** No auto-SSH, no agent running tests, no agent fetching logs. VM command history is
  monitored. AI chat on laptops is fine: copy code from the laptop, and a human types or pastes every VM command.
- All training happens on the VM (H100, Ubuntu 24.04, CUDA 13.0, Python 3.12).
- A submission is model files plus inference code, run on NEW data in an isolated VM with a **time limit**. Past the limit,
  execution is cut off and **only the predictions written so far are scored**. Always ship through `toolkit/anytime.py`.
- Four consecutive rounds: develop → submit → evaluate. Selected teams present to a technical jury, with Q&A.
- Never use other teams' outputs or work.

**Phase 1 simulator facts.** They may carry over if the generator is related (UNVERIFIED for Phase 2).

| Fact | Number |
|---|---|
| User tastes | isotropic, no archetypes |
| A 1-click user's taste direction vs their future clicks | cos ≈ 0.37 (0.46 at 2 clicks, 0.52 at 3) |
| Exposure sampler | roughly user-independent |
| A no-click slate's information | ~1/15 of a click |
| Item vectors | pinned by impressions (~0.1 click-equivalent each) |
| Only feature family that held on public | the recommender's exposure taxonomy (user segment × item group: L22 / SRS10c) |
| Blend vs best single model | blend +0.0015 AUC; a hero model was −0.0022 |

**Check on day 1: does the test set have several events per user?** If it does, a later event's click history can
reveal the labels of that user's earlier test rows (found in the rehearsal design, 8 Nov; on synthetic data the flag alone gave AUC 0.81).
That's a data leak. **Don't build on it.** Tell Luka, who decides whether to raise it with the organisers. It could also
make our own validation look too good if the validation split has the same structure.

**Phase 2 task (FACT: organisers' opening webinar, `docs/huawei_opening_webinar.pdf` slides 6 and 8):**
- *"Which item should your agent offer?"* Given *"a simulated marketplace and user histories"*, build *"a recommendation
  agent competing for user choice"*.
- For the same listener, our agent and rival agents each make **one offer**, and the simulated user responds to the offers.
- **Four rounds:** develop (initial data + feedback) → submit (*"models collected"*) → evaluate (*"run on new data"*) →
  *"release responses"* → learn for the next round. *"Start with a baseline. Improve quality and efficiency with each round."*
- Phase 1's p(click | history, item) is the building block. A logged click reflects both preference AND exposure, so
  correct for exposure when learning from released responses (Schnabel et al. 2016, propensity weighting).
- Reading list: SASRec, TIGER, HSTU, Schnabel 2016. Still unknown: the scoring rule, the number of rivals, the offer
  constraints and the time limit; all are revealed on site.

---

## Page 2: Gate rules (nothing ships without the gate owner)

1. **Pre-register** the change, its settings, the metric and the pass rule *before* any result is read.
   `toolkit.valid.preregister(...)`. A weight chosen after seeing results is fitting noise.
2. **Decide on the metric that decides the offer: the PAIRED CHOSEN RATE with a SEED BAG, not AUC** (9 Nov, scorer v2:
   AUC rose while the chosen rate didn't move). Average ≥ 3 model seeds per arm (`n_seeds=3`), compare the same
   users/requests, and include the between-fit variance in the SE. A single refit changes 23–42 % of picks.
   **Paired control:** the same pipeline and seeds with the change off.
3. **Select / confirm halves**, split by group. P(better) ≥ 0.85 on **both**. `toolkit.valid.gate(...)`
4. **Noise cost:** a new column at weight g costs ≈ k·g² even when useless. Require Δ ≥ 2× that cost. `noise_cost(...)`
5. **Transfer** (Phase 1 priors; re-fit from the first on-site scores):
   - val-backed ≈ 0.9;
   - within-group re-rank ≈ 0.35;
   - later-cut-only ≈ **0**, so price it at 0.
6. **Never submit on a local metric alone.** Log every external score next to its prediction in one table.
7. **Saturation:** after ~15 straight failures, stop tweaking. Audit the pipeline or find new information.
8. Check the ledger before starting an idea. About a third of Phase 1 ideas re-tested closed work.

---

## Page 3 (two sheets): one typist (Luka) + a laptop-AI reviewer, round by round

Commands: `venue/` @ **venue-v1** (= main 4e7d56c1); `venue/diagnose.py` + `run.sh diagnose` @ PR #46 a5ea25b3
(merges cleanly onto venue-v1; every command here was checked on that merge, 9 Nov). **Cut the release tarball from a
tagged main commit that contains both**: venue-v1 alone answers `run.sh diagnose` with `diagnose not in this bundle`.
Luka types every VM command. No agent, no git, no token on the VM. Never `/tmp`.
`CHECK PASS` = submit. `CHECK WARN` (wall > 0.5 × limit, users without an offer, model_share < 0.9, or no network
isolation) = `--fast` or the rung below. `CHECK FAIL` = never. Time-box: a rung not valid by its slot → ship the previous
rung. **Default every round: `mask`** (lane A best item minus items this user rejected or skipped from us). One change
per round; a round-to-round change below √2 × 2 SE (diagnose §6 prints the number) is noise.

**Once per tmux session** (`tmux new -s r1`; after an SSH drop `tmux attach -t r1`):
```bash
cd ~/tk && . ~/venue_work/env.sh                 # PY = the python bootstrap chose
N=1; L=60                                         # round number; the ANNOUNCED limit in seconds (imports count)
last() { ls -td ~/subs/R${N}_$1_* | grep -v partial | head -1; }    # B=$(last mask): newest mask bundle of round N
# export N_THREADS=8                              # only to leave cores free: it caps every thread pool (LightGBM, BLAS, polars)
# BUILD ALONE: a build sharing cores with another heavy job ran 8-28x slower (measured). One heavy job at a time; N_THREADS = free cores.
# Expected build (CPU, lane A): ~30 s at 1M GBDT rows, ~2-4 min at 5M rows; RAM ~1.35 GB per 1M rows (venue/README "Build time").
```

### A. First 30 minutes (Sat 11:10–11:40; drilled Thu, target < 10 min to READY)
```bash
# LAPTOP, own terminal, no agent in it (tarball built Fri: bash venue/make_tarball.sh --ref <tag> ~/tk_venue.tgz)
# wheels (Fri): download ALL assets of the GitHub release venue-wheels-v1 into ~/wheelhouse, then
#   cd ~/wheelhouse && md5sum -c MD5SUMS      # every line OK (28 wheels + requirements-slim.txt)
scp ~/tk_venue.tgz ~/tk_venue.tgz.md5 USER@VM:~ ; scp -r ~/wheelhouse USER@VM:~/wheelhouse   # start at 10:30
# VM
md5sum -c tk_venue.tgz.md5                        # "tk_venue.tgz: OK"      else: scp again
tar -xzf tk_venue.tgz && cd tk && md5sum -c --quiet MANIFEST.md5 && cat VERSION   # silent, then the commit/tag line
md5sum MANIFEST.md5                               # venue-v1 (8203787f) = 0a1927f1bea826ec4845b7bb5df0b90f; else wrong tarball
tmux new -s r1
bash venue/profile.sh --vm                        # GPU, tmux, disk, internet, /tmp, clock: photograph the table
bash venue/bootstrap.sh                           # last line READY      NOT READY → Plan B/C at 11:20
cp -r <VENUE_DATA_DIR> ~/raw && bash venue/profile.sh ~/raw    # copy: profile writes a .cache; schema → box E prompt 1
```
Adapter: the laptop AI writes `adapt.py` (comes over by scp + md5, never pasted): raw → `~/data/history.parquet`
(`event_id, user_id, item_id, timestamp, clicked`, dense int ids) + `dev_requests.jsonl` if requests are given; it keeps
its id maps in `~/data/` and has a `--responses` mode that converts released responses with the same maps.
```bash
md5sum ~/adapt.py                                 # = the md5 the laptop printed (scp'd to ~)
$PY ~/adapt.py ~/raw ~/data && bash venue/profile.sh ~/data     # int ids, clicked 0/1, no nulls in the 5 columns
bash venue/run.sh r0 ~/data ~/subs --round $N --limit $L        # CHECK PASS → SUBMIT NOW (target 12:00)
```
**Plan B** (wheels missing): copy `~/wheelhouse` again (USB), re-run `bash venue/bootstrap.sh` (installs only what is missing).
**Plan C** (no venv, pip blocked): `VENUE_PY=$(command -v python3) bash venue/run.sh r0lite ~/raw ~/subs/r0lite --limit $L`
(stdlib only; reads csv/tsv/jsonl, not parquet) → submit; then `VENUE_PY=$(command -v python3) VENUE_INSTALL_INTO_PY=1 bash venue/bootstrap.sh` (without the flag it only checks).
Our agents follow our contract (`agent.py --requests --history --feedback --out` → `user_id,item_id` lines). If the
venue's differs, the AI writes a thin wrapper; `check.sh` only proves our contract. **`mask` bakes our released rejections
into the bundle at BUILD time** (`--feedback F` = the released-responses file(s), comma-separated; `masked.npz`), so it
works even if the venue passes no feedback at run time. Build without `--feedback` → `!! WARN: mask == r2`: fine in round 1 only.
`ME` = **our label in the released agent column** (set it once from `head` of the file; no agent column → `--own-only`
instead of `--self`). The build must print `mask: baked N pairs for M users from K of our rows`, with N > 0. It refuses an
unknown label or event word and lists them: add `--map event:WORD=accept|reject` (or `--map THEIRCOL=agent`).
**Round diagnostic (`run.sh diagnose`, C): advisory only.** Its first line is always `POLICY: mask (DEFAULT)`; ship that.
A `CANDIDATE … (decide by hand)` line is a question for Luka + the laptop AI, never an instruction. Each needs outside
knowledge to tick: **`mnlclone`**: one rival (not us relabelled) offers our best item to ≥ 90 % of ALL our users and
requests, or nobody is credited on collisions (response AND reward 0), on both halves. **`r1 --fast`** (only printed when the
faster answer wins AND our collision rate ≥ 0.5): the rules sheet says speed decides ties. Never ship `r0` for speed: pure
popularity scored 0.06–0.10 vs mask 0.41–0.62 in faster-wins worlds (winston, PR #45). **`--value-col`**: the organisers'
scoring rule says a pick earns the item's value. Any doubt → keep `mask`.

### B. Round 1 (11:30–13:00 + 14:00–15:30; freeze 15:00)
```bash
bash venue/run.sh mask ~/data ~/subs --round $N --limit $L      # THE DEFAULT (nothing to mask yet in round 1)
B=$(last mask); tail -3 ~/venue_work/scores.tsv                 # PASS, coverage 1.0000, model_share ≥ 0.9
```
`BUILD FAILED` → box E prompt 2 with the last 30 lines (r0 stays submitted). Training long? Add `--detach`: it prints
attach / `tail -f` log / status; the same command again = status only; `--restart` = kill and rerun. **Before lunch:**
any long job goes in with `--detach`. **Switch rules from the Challenge Introduction answers** (SCENARIOS §1; else `mask`):

| They said / the data shows | Ship instead of `mask` |
|---|---|
| identical offers earn **nobody** anything, or rivals offer our best item to ≥ 90 % of users (a twin) | `mnlclone` (2nd/3rd item if a clone takes our best) |
| the **fastest** answer wins ties (rules sheet) | `mask` (it beat re-offer and popularity vs bots); `r1 --fast` only if we also collide on ≥ 50 % of requests (clones: 0.576 vs mask 0.338). **Never `r0`** |
| the **rules** say a pick earns the item's value (column COL) | `bash venue/run.sh mask ~/data ~/subs --round $N --limit $L --value-col COL` |
| whole history ≤ 3 days (`profile.sh` WARN short history) | `r1` (S7: lane A near chance) |
| median < 10 events/user (`profile.sh` NOTE thin history) | stay on `mask`; in round 2, compare r1 vs mask on the round-1 responses (paired, both halves) |

Never: the future-value bonus; `policy`/`calibrate`/`learn` as default (none beat laneA_mask in the sweep); a switch on
a sub-2-SE difference. Freeze (15:00):
```bash
bash venue/check.sh $B --limit $L && head -20 $B/BUILD.json     # CHECK PASS; rung, data md5, commit → box E → SUBMIT
```

### C. R1 → R2 gap (15:30–16:00): diagnose; stay on `mask` unless a CANDIDATE's CHECKs all tick
`FB` = released responses (file, glob or folder; parquet/csv/tsv/jsonl) after `~/adapt.py --responses`; `RQ` = round-1
requests. Other column names: `--map their_col=canonical`; ours not labelled `self`: `--self $ME`. Point `FB` at ONE
copy of the release (in our harness `released/us`, not `released/`): collisions ≈ 1.000 means rows were read twice.
```bash
B=$(last mask)        # the bundle we submitted: --model reads its native model files
bash venue/run.sh diagnose FB --model $B --requests RQ --data ~/data --limit $L | tee ~/venue_work/logs/diag_r$N.txt  # < 1 min
```
Screen order: `POLICY: mask (DEFAULT)`, its `do:` (the round-2 mask command with `--feedback`/`--self` filled in:
runnable as printed), then any `CANDIDATE … (decide by hand; advisory, NOT the policy)` with its own `do (only if every
CHECK is ticked):` and three `CHECK [ ]` lines, then `WORLD:` / `why:`, then sections 1–6. Read **6 NOISE** first,
then **4 COLLISIONS**. The user model (2) and the best family (5) are informational: they never move the policy.

| diagnose shows | Round 2 ships |
|---|---|
| no CANDIDATE line | `mask` (the `do:` line) |
| `CANDIDATE mnlclone` (nobody credited, or one rival = a twin) | `mnlclone` only if every CHECK ticks (rules above); else `mask` |
| `CANDIDATE r1 --fast` (faster wins + our collisions ≥ 0.5) | `r1 --fast` only if every CHECK ticks; else `mask`. Never `r0` |
| `CANDIDATE mask --value-col value` | only if the scoring rule pays item values; else `mask` |
| a CHECK you cannot tick, or any doubt | `mask` |

No responses yet → `mask` on the round-2 data. `--refit-out DIR` only feeds `policy`/`calibrate --from DIR`: not shipped.

### D. Round 2 (16:00–19:00; freeze 18:30)
```bash
N=2; $PY ~/adapt.py ~/raw2 ~/data && bash venue/profile.sh ~/data   # only if new data came; else skip
bash venue/run.sh r0 ~/data ~/subs --round $N --limit $L        # safety net first, every round → SUBMIT
F=<released responses, rounds 1..N-1, comma-separated>        # wherever the organisers put them
bash venue/run.sh mask ~/data ~/subs --round $N --limit $L --feedback $F --self $ME   # or table C's choice; must print "mask: baked N pairs", N > 0
B=$(last mask); bash venue/check.sh $B --limit $L && head -20 $B/BUILD.json   # freeze → box E → SUBMIT
```

### E. Overnight (Sat 19:00 → Sun 10:00; launch by 20:30, hard stop 01:00)
VM, only if jobs may run overnight: `bash venue/run.sh mask ~/data ~/subs --round 3 --limit $L --feedback $F --self $ME --detach` on the data
with the released rounds appended and `F` = the round 1–2 responses (nothing heavier is wired into run.sh: `r3`/`r4` build r2). Before bed `cat` the status
file it printed: RUNNING. Laptop (data stays on the VM unless A1 allows): paste `diag_r1.txt` + `diag_r2.txt` to the AI
and answer in writing: does the same CANDIDATE appear on BOTH rounds, with every CHECK ticked? Did our share move with
the rung or within noise (√2 × 2 SE)? Which single change for round 3, with its pre-registered gate? Round-3 code only if a rule holds; it comes as a
new tarball (`make_tarball.sh`, scp, `md5sum -c`, unpack into a fresh `~/v2/`). Fill the deck's results table.

### F. Round 3 (Sun 10:00–13:00; freeze 12:30) and Round 4 (14:00–16:00; freeze 15:30)
R3: status file says `DONE exit=0` → `N=3; B=$(last mask); bash venue/check.sh $B --limit $L` → box E → SUBMIT.
**R4 = the R3 recipe, frozen**, rebuilt only to bake in the round-3 responses (the mask is fixed at build time), plus
small gated changes only (the deck is finished first). No round-3 responses yet → submit the R3 bundle as it is:
```bash
N=4; L=<round-4 limit>; F=<responses rounds 1-3>
bash venue/run.sh mask ~/data ~/subs --round 4 --limit $L --feedback $F --self $ME    # same rung as R3
B=$(last mask); bash venue/check.sh $B --limit $L --n-req 50000             # PASS at the real size? → SUBMIT
```
WARN at the new limit → `bash venue/run.sh mask ~/data ~/subs --round 4 --limit $L --fast`. No new rung in round 4.

### Box E: the laptop-AI reviewer (second pair of eyes; never touches the VM)
The builder never reviews their own work: before EVERY submission, paste into a fresh chat (start with
`AI_DRIVER_PROMPTS.md` block 0). **Paste:** the round rules (photo text); `head -20 $B/BUILD.json`; `tail -3` of
`scores.tsv`; the CHECK line; the diagnose screen; for a code change, the `diff -u`. **Never:** passwords, keys, the SSH
command, raw data rows (until A1 is answered), anything from other teams.

1. *Adapter:* "Here is `profile.txt` (schema only) and the venue's contract. Write `adapt.py RAW OUT` → OUT/history.parquet (event_id, user_id, item_id, timestamp, clicked; dense ints) + dev_requests.jsonl, keeping id maps in OUT; `--responses` converts released responses with the same maps. polars only. Print its md5."
2. *Broken:* "Command: … Last 30 lines: … Smallest fix as a diff, plus one command to confirm it."
3. *GO / NO-GO:* "I am about to submit. BUILD.json, scores.tsv, CHECK line, rules: … Check: CHECK PASS; the rung the switch table chose (default mask); limit = announced; data md5 = today's adapted data; coverage 1.0000; model_share ≥ 0.9; wall ≤ 0.5 × limit. Answer GO or NO-GO with one reason."
4. *Diagnose:* "Diagnose output: … rules sheet: … Is there a CANDIDATE line, and can EVERY one of its CHECK lines be ticked from the rules sheet / data dictionary (not from the diagnose numbers)? If not, the answer is: stay on mask (the POLICY `do:` line)."

---

## Page 4: Time budget checklist (each round)

- [ ] **T+0:** read the round's rules. Write down the **time limit**, whether model load counts, GPU at inference
      (yes/no), output format and the metric. Ask the organisers at once if any of these is unclear.
- [ ] **T+15 min:** data profiled; validation split mimics the test (same population, time gap, selection rule).
- [ ] **T+60 min:** baseline submitted through `anytime.py`. **A valid submission exists from now on.**
- [ ] **Profile:** `budget_table(profile_stages(...))` on the real test size. Ship stages only if total time < 0.7 × limit.
- [ ] `budget_s` = limit − (model load + 20 % margin). The isolated VM may be slower than ours.
- [ ] **Timed dry run** of the exact submission folder, from a fresh shell, on a copy of the test-shaped data.
- [ ] **Freeze 30 min** before each deadline: only gated changes, then a dry run, then submit. No last-minute heroes.
- [ ] **After scoring:** record predicted vs actual in the scores table and update the transfer factors.

**Risks to watch:**
- **GPU paths: MEASURED on an H100 with the venue's CUDA 13.0 driver** (9 Nov, `toolkit/gpu_smoke/RESULTS.md`):
  - torch 2.15 cu132 runs, faiss-gpu 1.15.1 works (61× CPU), and slatenet passes.
  - GBDT: CatBoost GPU is the fastest and has the best AUC; XGBoost GPU is 3.9× faster than CPU. The PyPI LightGBM
    wheel has **no CUDA** (a source build takes 51 s and makes it 2× faster). **Default: CatBoost GPU → XGBoost GPU →
    LightGBM CPU.**
  - SASRec: use **fp32** (bf16 was slower and lost 0.045 AUC); 7 s/epoch at 30k users / 20k items.
  - Inference for 100k users × 20 candidates: model load ≤ 0.03 s. `import torch` alone costs 1–3 s in a fresh
    process, so keep a numpy + GBDT path when the limit is tight.
  If something still fails, use CPU (`gbdt.fit` falls back automatically). Don't debug builds mid-round.
- **`check.sh` network cut:** `unshare -n` needs user namespaces, which Ubuntu 24.04 restricts for non-root users. If
  it's blocked, `check.sh` prints a WARN and runs the dry run **with** the network. That's fine: just make sure the
  agent never fetches anything (the bundle audit already refuses URLs in configs).
- **The inference VM may differ from the training VM.** Use the fewest dependencies possible; numpy + lightgbm is safest.
