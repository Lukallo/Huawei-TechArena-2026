# Phase 2 cheat sheets (print pages 1, 2, 3, 3b and 4; page 3 takes two sheets)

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

## Page 3 (two sheets): Saturday, step by step. Type each line in order; check what you should see.

Code: tag **venue-v1** = commit 8203787f (it contains `venue/diagnose.py`). Every command below was run in this order
from an empty home on venue-v1 (10 Nov, synthetic data + the practice market; `$HOME/e2e_logs/linear_sheet*.log`).
Numbers on the day differ; the words in `code` should match. Luka types every VM command. No agent on the VM. Never
`/tmp`. `<…>` = fill in on the day. When a step says **→ D#**, the decision is on page 3b.
`CHECK PASS` = submit. `CHECK WARN` → **D5**. `CHECK FAIL` = never submit; ship the previous bundle.

### Saturday morning (11:10; target: r0 submitted by 12:00)

**S1. Log in** (laptop PowerShell): `ssh -i $HOME\.ssh\techarena_ed25519 -p <PORT> root@<IP>`
→ a root prompt on the VM.

**S2.** `tmux new -s sat` → a green bar at the bottom. After an SSH drop: log in (S1), then `tmux attach -t sat`.

**S3. Make a deploy key on the VM:**
`ssh-keygen -t ed25519 -f ~/.ssh/deploy -N "" -C techarena-vm && cat ~/.ssh/deploy.pub`
→ one line `ssh-ed25519 AAAA… techarena-vm`.

**S4. On the laptop browser:** GitHub → Lukallo/Huawei-TechArena-2026 → Settings → Deploy keys → Add deploy key. Paste
the S3 line, title `techarena-vm`, **leave "Allow write access" unticked**.

**S5. Clone the release** (one line):
`cd ~ && GIT_SSH_COMMAND="ssh -i ~/.ssh/deploy -o StrictHostKeyChecking=accept-new" git clone --branch venue-v1 --depth 1 git@github.com:Lukallo/Huawei-TechArena-2026.git tk && cd ~/tk && git log --oneline -1`
→ a "detached HEAD" note (normal), then `8203787 Merge pull request #54 from Lukallo/marsellus/venue-fixes`.
Clone fails or hangs > 1 min (GitHub unreachable) → **Plan B** (end of this page), then continue at S6.

**S6. Install:** `VENUE_OPT_BUDGET=0 bash venue/bootstrap.sh`
→ a package table, then last line `READY  (bootstrap …s)  PY=/root/venue_work/venv/bin/python` (≤ 152 s from PyPI: the
rehearsal took 152 s including optional packages). Lines `optional: budget 0s used up, skipping …` and `missing (optional: …)` are **fine to ignore**:
r0, r1, r2, mask and diagnose don't need those packages (S19 installs them later, only if needed).
`NOT READY` and a line with `PyPI: unreachable` → the VM has no internet: do **S6w**, then S6 again.
**S6w** (only then). Laptop: `scp -P <PORT> -i $HOME\.ssh\techarena_ed25519 -r <core wheels> root@<IP>:~/wheelhouse`
(muthur posts the folder name). VM: `cd ~/wheelhouse && md5sum -c MD5SUMS && cd ~/tk` → every line `OK`.
Still NOT READY → **Plan C**.

**S7.** `bash venue/profile.sh --vm` → lines `host`, `os`, `gpu`, `cuda`, `tmux`, `cores`, `ram`, `disk`, `python`,
`torch`, `internet`, `/tmp`, `clock`, then `== saved /root/venue_work/logs/vm_check.txt`. Photograph it.

**S8.** `. ~/venue_work/env.sh && L=<announced limit in seconds> && echo $PY $L`
→ `/root/venue_work/venv/bin/python <limit>`. **Do S8 again in every new terminal or tmux window.**

**S9. Copy their data** (profile writes a cache, so never profile the original):
`cp -r <VENUE_DATA_DIR> ~/raw && bash venue/profile.sh ~/raw`
→ one block per file (column, type, nulls, unique, role guess), then `== profile: exit 0 in …s; saved …/profile.txt`.

**S10. Our format?** If ~/raw already has `history.parquet` with `event_id, user_id, item_id, timestamp, clicked`
(int ids): `cp -r ~/raw ~/data` and go to S13. Otherwise S11.

**S11. Adapter.** Paste `~/venue_work/logs/profile.txt` (schema only, no data rows) and their contract into the laptop AI
with **prompt 1** (box E). It writes `adapt.py` and prints its md5. Laptop:
`scp -P <PORT> -i $HOME\.ssh\techarena_ed25519 adapt.py root@<IP>:~/`
VM: `md5sum ~/adapt.py` → the same md5 the laptop printed. Different → scp again.

**S12.** `$PY ~/adapt.py ~/raw ~/data && bash venue/profile.sh ~/data`
→ `label column: clicked; ids: user int, item int`, then `== profile: exit 0`. On thin data also
`NOTE thin history: …` or `WARN short history` → **D1** (the note alone is normal).

**S13. r0 first, the safety net:** `bash venue/run.sh r0 ~/data ~/subs --round 1 --limit $L`
→ `CHECK PASS: R1_r0_8203787_HHMM: wall …s <= 0.5 x limit …s, coverage 100%, isolated`, then
`== run r0: total …s -> /root/subs/R1_r0_8203787_HHMM`.

**S14.** `B=$(ls -td ~/subs/R1_r0_* | grep -v partial | head -1) && echo $B` → that folder. **Box E prompt 3, then
SUBMIT `$B`** the way the organisers say. A valid submission exists from now on.

**S15. mask, the default:** `bash venue/run.sh mask ~/data ~/subs --round 1 --limit $L`
→ `!! WARN: mask == r2 (no feedback baked in)` (fine in round 1 only), then
`CHECK PASS: R1_mask_…: wall …s <= 0.5 x limit …s, coverage 100%, isolated, model share 100.0%`.
`BUILD FAILED` → box E prompt 2 with the last 30 lines; r0 stays submitted. Training long → **D6** (`--detach`).

**S16.** `B=$(ls -td ~/subs/R1_mask_* | grep -v partial | head -1) && echo $B`

**S17. Freeze check (15:00):** `bash venue/check.sh $B --limit $L && head -20 $B/BUILD.json && tail -3 ~/venue_work/scores.tsv`
→ `CHECK PASS: R1_mask_…`, then BUILD.json (`"built_rung": "mask"`, `"git": "8203787…"`, `history_md5`), then
three score lines (PASS, coverage 1.0000, model share ≥ 0.9).

**S18. Box E prompt 3 (GO / NO-GO), then SUBMIT `$B`.** Switch rules from the Challenge Introduction → **D1**.

**S19. Optional packages, only if a gated change needs faiss / catboost / xgboost** (never for mask):
`VENUE_OPT_BUDGET=900 nohup bash venue/bootstrap.sh > ~/venue_work/logs/bootstrap_opt.log 2>&1 &`
Later `tail -1 ~/venue_work/logs/bootstrap_opt.log` → `READY …`. It never touches the required packages.

### Round 2 (gap 15:30–16:00; round 16:00–19:00, freeze 18:30)

**S20. Responses in our format:** `mkdir -p ~/fb && $PY ~/adapt.py --responses <released round-1 file> ~/fb/r1.parquet`
(no adapter, S10: `cp <released round-1 file> ~/fb/`). Write down **OUR LABEL** = our name in the file's agent
column (unsure? S21 with any label stops and prints the labels in the file; no agent column → **D4**).

**S21. Diagnose** (B = the round-1 bundle we submitted; < 1 min):
`B=$(ls -td ~/subs/R1_mask_* | grep -v partial | head -1) && bash venue/run.sh diagnose ~/fb/r1.parquet --model "$B" --requests <round-1 requests> --data ~/data --limit $L --subs ~/subs --self <OUR LABEL> | tee ~/venue_work/logs/diag_r1.txt`
→ progress lines, a line of `=====`, then `POLICY: mask (DEFAULT)` and its `do:` (the round-2 mask command).
`CANDIDATE …` lines are questions, not instructions → **D2**. `DIAGNOSE STOPPED: no rows for agent …` lists the
labels in the file: fix OUR LABEL and run S21 again.

**S22. New round data?** Repeat S12 on the round-2 data (`$PY ~/adapt.py <round-2 data> ~/data && bash venue/profile.sh ~/data`).
Same data → skip.

**S23. r0 again** (every round): `bash venue/run.sh r0 ~/data ~/subs --round 2 --limit $L` → `CHECK PASS: R2_r0_…`.
`B=$(ls -td ~/subs/R2_r0_* | grep -v partial | head -1)` → box E prompt 3 → SUBMIT `$B`.

**S24. mask with our rejections baked in:**
`bash venue/run.sh mask ~/data ~/subs --round 2 --limit $L --feedback ~/fb --self <OUR LABEL>`
→ `mask: baked N pairs for M users from K of our rows (label …)` with **N > 0**, then `CHECK PASS: R2_mask_…`.
Refused (`no row has agent == …; labels in the file: {…}`) → fix OUR LABEL. Unknown event word → **D4**.

**S25.** `B=$(ls -td ~/subs/R2_mask_* | grep -v partial | head -1) && bash venue/check.sh $B --limit $L && head -20 $B/BUILD.json`
→ `CHECK PASS: R2_mask_…` → box E prompt 3 → **SUBMIT `$B`**.

### Overnight (Sat 19:00 → Sun 10:00; launch by 20:30)

**S26.** Round-2 responses into `~/fb/r2.parquet` (as S20). New data → S12.
**S27.** `bash venue/run.sh mask ~/data ~/subs --round 3 --limit $L --feedback ~/fb --self <OUR LABEL> --detach`
→ `detached in tmux session venue_r3_mask_…` and three lines `attach:`, `log:`, `status:`.
Typing the same command again only prints `already running (…): NOT touched`.
**S28. Before bed:** `cat ~/venue_work/logs/run_r3_mask_*.status` → `RUNNING since …` (later `DONE exit=0 HH:MM:SS`).
**S29. Laptop:** paste `diag_r1.txt` (+ `diag_r2.txt`: S21 with the R2 bundle and `~/fb/r2.parquet`) to the AI → **D3**.

### Round 3 (Sun 10:00–13:00; freeze 12:30)

**S30.** `cat ~/venue_work/logs/run_r3_mask_*.status` → `DONE exit=0 …` (`FAILED` → `tail -30` of the `log:` file → box E prompt 2).
**S31.** `B=$(ls -td ~/subs/R3_mask_* | grep -v partial | head -1) && bash venue/check.sh $B --limit $L`
→ `CHECK PASS: R3_mask_…` → box E prompt 3 → **SUBMIT `$B`**.

### Round 4 (14:00–16:00; freeze 15:30): the round-3 recipe, rebuilt only to bake in round-3 responses

**S32.** `L=<round-4 limit>`; round-3 responses into `~/fb/r3.parquet` (as S20). None yet → submit the S31 bundle as it is.
**S33.** `bash venue/run.sh mask ~/data ~/subs --round 4 --limit $L --feedback ~/fb --self <OUR LABEL>`
→ `mask: baked N pairs …` (N larger than in round 3), then `CHECK PASS: R4_mask_…`.
**S34.** `B=$(ls -td ~/subs/R4_mask_* | grep -v partial | head -1) && bash venue/check.sh $B --limit $L --n-req 50000`
→ `CHECK PASS` at the real size → box E prompt 3 → **SUBMIT `$B`**. WARN → **D5**. No new rung in round 4.

### Plan B: GitHub unreachable from the VM (instead of S3–S5)
Laptop, Git Bash in the repo clone (build it Friday): `git fetch --tags origin && bash venue/make_tarball.sh --ref venue-v1 ~/tk_venue.tgz`
→ `bundle … md5 <M>  version: 8203787f venue-v1`. Same Git Bash:
`scp -P <PORT> -i ~/.ssh/techarena_ed25519 ~/tk_venue.tgz ~/tk_venue.tgz.md5 root@<IP>:~/`. VM:
1. `cd ~ && md5sum -c tk_venue.tgz.md5` → `tk_venue.tgz: OK` (else scp again)
2. `tar -xzf tk_venue.tgz && cd tk && md5sum -c --quiet MANIFEST.md5 && cat VERSION` → silent, then `8203787f venue-v1 <date>`
3. `grep -v '  VERSION$' MANIFEST.md5 | md5sum` → **`3a92d43021e6f265c02a9440940015d4`** (else wrong code: stop)

Continue at S6. Bundle names then read `R1_mask_8203787f_…` (8 characters); the `ls -td` lines still match.

### Plan C: no venv and pip blocked (bootstrap NOT READY after S6w)
**Not for string item ids** (r0lite skips them, so it has no popular items): with string ids, keep fixing bootstrap.
`VENUE_PY=$(command -v python3) bash venue/run.sh r0lite ~/raw ~/subs/r0lite --limit $L` → `CHECK PASS: r0lite`
→ SUBMIT `~/subs/r0lite` (standard library only; reads csv/tsv/jsonl, not parquet; its check needs a
`*requests*.jsonl` inside ~/raw: copy their requests file in first). Then
`VENUE_PY=$(command -v python3) VENUE_INSTALL_INTO_PY=1 bash venue/bootstrap.sh` (without the flag it only checks).

### Afterwards
Delete the deploy key: GitHub → Settings → Deploy keys → `techarena-vm` → Delete.

### Box E: the laptop-AI reviewer (second pair of eyes; never touches the VM)
The builder never reviews their own work: before EVERY submission, paste into a fresh chat (start with
`AI_DRIVER_PROMPTS.md` block 0). **Paste:** the round rules (photo text); `head -20 $B/BUILD.json`; `tail -3` of
`scores.tsv`; the CHECK line; the diagnose screen; for a code change, the `diff -u`. **Never:** passwords, keys, the SSH
command, raw data rows (until A1 is answered), anything from other teams.

1. *Adapter:* "Here is `profile.txt` (schema only) and the venue's contract. Write `adapt.py RAW OUT` → OUT/history.parquet (event_id, user_id, item_id, timestamp, clicked; dense ints) + dev_requests.jsonl, keeping id maps in OUT; `adapt.py --responses IN OUT.parquet` converts released responses with the same maps. polars only. Print its md5."
2. *Broken:* "Command: … Last 30 lines: … Smallest fix as a diff, plus one command to confirm it."
3. *GO / NO-GO:* "I am about to submit. BUILD.json, scores.tsv, CHECK line, rules: … Check: CHECK PASS; the rung the switch table chose (default mask); limit = announced; data md5 = today's adapted data; coverage 1.0000; model_share ≥ 0.9; wall ≤ 0.5 × limit. Answer GO or NO-GO with one reason."
4. *Diagnose:* "Diagnose output: … rules sheet: … Is there a CANDIDATE line, and can EVERY one of its CHECK lines be ticked from the rules sheet / data dictionary (not from the diagnose numbers)? If not, the answer is: stay on mask (the POLICY `do:` line)."

---

## Page 3b (one sheet): decisions. The steps on page 3 point here.

**Default every round: `mask`** (lane A's best item minus the items this user rejected or skipped from us). One change
per round; a round-to-round change below √2 × 2 SE (diagnose §6 prints the number) is noise. Time-box: a rung not
valid by its slot → ship the previous rung. Any doubt → `mask`.

### D1. Switch rules from the Challenge Introduction answers (SCENARIOS §1; else `mask`)

| They said / the data shows | Ship instead of `mask` |
|---|---|
| identical offers earn **nobody** anything, or rivals offer our best item to ≥ 90 % of users (a twin) | `mnlclone` (2nd/3rd item if a clone takes our best) |
| the **fastest** answer wins ties (rules sheet) | `mask` (it beat re-offer and popularity vs bots); `r1 --fast` only if we also collide on ≥ 50 % of requests (clones: 0.576 vs mask 0.338). **Never `r0`** |
| the **rules** say a pick earns the item's value (column COL) | `bash venue/run.sh mask ~/data ~/subs --round <N> --limit $L --value-col COL` |
| whole history ≤ 3 days (`profile.sh` WARN short history) | `r1` (SCENARIOS S7: lane A near chance) |
| median < 10 events/user (`profile.sh` NOTE thin history) | stay on `mask`; in round 2, compare r1 vs mask on the round-1 responses (paired, both halves) |

**Never ship `r0` for speed:** pure popularity scored 0.06–0.10 vs mask 0.41–0.62 in faster-wins worlds (winston, PR #45).
Never: the future-value bonus; `policy`/`calibrate`/`learn` as default (none beat laneA_mask in the sweep); a switch on
a sub-2-SE difference.

### D2. The diagnose screen (S21): advisory only; stay on `mask` unless a CANDIDATE's CHECKs all tick
Screen order: `POLICY: mask (DEFAULT)`, its `do:` (the round-2 mask command with `--feedback`/`--self` filled in:
runnable as printed), then any `CANDIDATE … (decide by hand; advisory, NOT the policy)` with its own `do (only if every
CHECK is ticked):` and three `CHECK [ ]` lines, then `WORLD:` / `why:`, then sections 1–6. Read **6 NOISE** first,
then **4 COLLISIONS**. The user model (2) and the best family (5) are informational: they never move the policy.
Point diagnose at ONE copy of the release (in the practice market `released/us`, not `released/`): collisions ≈ 1.000
means rows were read twice. Other column names: `--map their_col=canonical`.

| diagnose shows | Round 2 ships |
|---|---|
| no CANDIDATE line | `mask` (S24) |
| `CANDIDATE mnlclone` (nobody credited, or one rival = a twin) | `mnlclone` only if every CHECK ticks; else `mask` |
| `CANDIDATE r1 --fast` (faster wins + our collisions ≥ 0.5) | `r1 --fast` only if every CHECK ticks; else `mask`. Never `r0` |
| `CANDIDATE mask --value-col value` | only if the scoring rule pays item values; else `mask` |
| a CHECK you cannot tick, or any doubt | `mask` |

What ticks a CHECK (outside knowledge, never the diagnose numbers): **`mnlclone`**: one rival (not us relabelled)
offers our best item to ≥ 90 % of ALL our users and requests, or nobody is credited on collisions (response AND reward
0), on both halves. **`r1 --fast`** (printed only when the faster answer wins AND our collision rate ≥ 0.5): the rules
sheet says speed decides ties. **`--value-col`**: the organisers' scoring rule says a pick earns the item's value.
No responses yet → `mask` on the round-2 data. `--refit-out DIR` only feeds `policy`/`calibrate --from DIR`: not shipped.

### D3. Overnight review (S29, laptop; data stays on the VM unless A1 allows)
Answer in writing: does the same CANDIDATE appear on BOTH rounds, with every CHECK ticked? Did our share move with the
rung or within noise (√2 × 2 SE)? Which single change for round 3, with its pre-registered gate? Round-3 code only if a
rule holds; it comes as a new tarball (`make_tarball.sh --ref <new tag>`, scp, `md5sum -c`, unpack into a fresh `~/v2/`).
Fill the deck's results table. Round 4 = the round-3 recipe, frozen; small gated changes only, the deck finished first.

### D4. The mask build refuses the feedback
`mask` bakes our released rejections into the bundle at BUILD time (`--feedback` = file, glob or folder, comma-separated;
`masked.npz`), so it works even if the venue passes no feedback at run time. It refuses an unknown label or event word
and lists them: add `--map event:WORD=accept|reject` (or `--map THEIRCOL=agent`). No agent column at all (only our
rows) → `--own-only` instead of `--self`. Our agents follow our contract (`agent.py --requests --history --feedback
--out` → `user_id,item_id` lines); if the venue's differs, the AI writes a thin wrapper; `check.sh` only proves ours.

### D5. CHECK WARN
WARN = wall > 0.5 × limit, users without an offer, model_share < 0.9, or no network isolation. → add `--fast` to the
same run.sh line, or the rung below. Isolation WARN alone (`unshare -n` blocked) is fine if the agent fetches nothing.

### D6. Long builds
Add `--detach` to the run.sh line: it prints attach / `tail -f` log / status; the same command again = status only;
`--restart` = kill and rerun. Before lunch any long job goes in with `--detach`. Build alone: a build sharing cores
with another heavy job ran 8–28× slower (measured); one heavy job at a time, or `N_THREADS=<free cores>` before
`bash venue/run.sh`. Expected (CPU, lane A): ~30 s at 1M GBDT rows, ~2–4 min at 5M rows; RAM ~1.35 GB per 1M rows.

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
