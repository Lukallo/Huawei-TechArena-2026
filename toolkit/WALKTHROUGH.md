# Code walkthrough for Luka (Thursday, 60 minutes)

Goal: by the end, you can say aloud what every module does, run it once on synthetic data, and know what breaks on the
day and how to fix it. The order is the order you'll use things on Saturday. The jury will ask "what did you build
before the event and what on site?" and "how did you use AI?": this walkthrough is the answer to the first question.

Every command below was run on 9 Nov on a 4-core CPU box (no GPU, `N_THREADS=2`) from the branch named in its section
heading; times are from that run. The page-3 cheat sheet has the venue versions of the same commands.

---

## 0. Setup (do it before the hour; ~3 min)

On the laptop, from your clone (laptop only: never git on the VM). One folder per branch, so nothing gets mixed:
```bash
git fetch origin
for b in main marsellus/venue marsellus/diagnose marsellus/scorer-v2 marsellus/market-v3 marsellus/datasets \
         winston/ope-solver marsellus/sasrec-v2; do git worktree add ~/walk/${b#*/} origin/$b; done
python ~/walk/main/make_synth.py --out ~/walk/synth --users 3000 --items 2000   # 13 s: 370k rows, Phase 1 format
export N_THREADS=2 VENUE_WORK=~/walk/vw TMPDIR=~/walk/tmp; mkdir -p ~/walk/tmp   # never /tmp
```
`make_synth.py` builds a fake Phase 1 world (users and items are unit vectors; a user picks from a 10-item slate by a
softmax with a "no click" option). Nothing below needs the private data. torch is only needed for §13 and §14
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

---

## 1. What we know vs what we assume (5 min; from `toolkit/SCENARIOS.md` §0, `marsellus/docs` fd1e7898)

**Known (organisers' email + webinar slides):**
- Each round, our agent and Agents A and B each make **one offer** to the same simulated listener; the listener responds.
- Four rounds: develop → submit (models collected) → evaluate on new data → responses released → learn.
- Inference runs on new data in an isolated VM with a **time limit**; only predictions written before the cut-off count.
- All training happens on the VM (H100, Ubuntu 24.04, CUDA 13.0, Python 3.12). No agent touches the VM.
- Events are typed (played / skipped / replayed), time matters, the catalogue changes (new items appear).
- A logged click reflects preference AND exposure (Schnabel 2016). Phase 1's p(click | history, item) is the building block.
- "Improve quality **and efficiency** each round."

**Assumed (listen for each at the Challenge Introduction):**
- H1: the score is our share of listeners who pick our offer. → maximise P(we win), not p(click).
- H2 / H3: Agents A/B are other finalists (strong, similar) or fixed house bots (predictable).
- H4: efficiency is scored, not just a cut-off. H5: later rounds weigh more.
- H6: responses are typed events, not a binary click. H7 / H9: how ties and collisions are credited (split, first,
  nobody, fastest).
- H8: how the user chooses: a soft probability (U1), a threshold + best offer (U2), a threshold + random acceptable
  offer (U3), position bias (U4).
- H10–H15: the simulator is itself a model; fatigue / novelty; accepted offers feed later histories; item values or
  caps; rivals retrain; per-round differences under 2 SE are noise.

**Default plan that follows:** ship `run.sh mask` (laneA_mask: lane A's best item minus items the user already rejected from us) every round; switch only on a format answer or
a > 2 SE diagnostic (cheat sheet page 3, tables B and C). The questions to ask are at the end of SCENARIOS §0.

---

## 2. Getting the code onto the VM: `venue/make_tarball.sh`, `venue/common.sh` (3 min) — `marsellus/venue` ea7256f6

**What.** `make_tarball.sh` (laptop only) packs the committed files of one tagged commit (`git archive`) into
`tk_venue.tgz`, with a `VERSION` file and an md5 of every file inside (`MANIFEST.md5`), plus `tk_venue.tgz.md5` next to
it. On the VM you check both md5s; no git and no token ever reach the VM. `common.sh` is sourced by every venue script:
it fixes the work dir (`~/venue_work`, never `/tmp`), the python (`PY`) and the thread count.

**Run.** `cd ~/walk/venue && bash venue/make_tarball.sh ~/walk/tk_venue.tgz` (prints md5 and the VM commands; it warns
"carries no tag" because only Luka/Adarsh set the release tag).

**On the day.** md5 mismatch → copy again. Uncommitted laptop changes are NOT in the tarball (it says so). The tag must
include `venue/diagnose.py` from `marsellus/diagnose` (today the two branches conflict in `run.sh`; see the end).

## 3. First login: `venue/profile.sh --vm`, `venue/bootstrap.sh` (4 min) — `marsellus/venue` ea7256f6

**What.** `profile.sh --vm` changes nothing: it prints GPU, tmux, cores, RAM, disk, python, torch/CUDA, whether PyPI
answers, whether `/tmp` is noexec, and the clock, and saves it. `bootstrap.sh` makes a venv that reuses the VM's own
packages (`--system-site-packages`, so the provided torch is never reinstalled), installs each missing package alone
(wheelhouse first, then PyPI), and ends with a table and `READY` / `NOT READY`. It is idempotent: run it again any time.

**Run.** `cd ~/walk/venue && bash venue/profile.sh --vm && bash venue/bootstrap.sh`

**On the day.** NOT READY → Plan B (copy the wheelhouse again, re-run) or Plan C (`r0lite`, standard library only;
cheat sheet page 3, A). PEP 668 "externally managed" blocks pip into the system python: only a venv or the organisers
help. `pyarrow` missing alone makes it NOT READY (it is in the required list).

## 4. First look at the data: `toolkit/load.py` via `venue/profile.sh DATA` (3 min) — `main` 6fb9519d

**What.** Profiles every csv / tsv / parquet / json(l) / npz file in a folder: type, nulls, unique counts, ranges, and a
guess of each column's role (id, time, TARGET?, list, category, number). Polars if installed, else pandas. This table
(schema only) is what you paste to the laptop AI to get the adapter written.

**Run.** `cd ~/walk/main && python -m toolkit.load ~/walk/synth` (10 s)

**On the day.** It writes a `.cache` folder inside the data folder: if the venue's data is read-only, copy it to
`~/raw` first. Check here whether a user has several test events (the Page 1 label-leak check).

## 5. The adapter: `phase2/INTERFACE.md`, `phase2/data/adapters.py` (5 min) — `marsellus/datasets` 3dab7b27

**What.** Everything we built reads one format: `history.parquet` with `event_id, user_id, item_id, timestamp, clicked`
(dense integer ids), plus `requests.jsonl` lines carrying each user's recent history. `INTERFACE.md` defines the three
calls every model answers: `candidates` (shortlist ~50 items per user), `score` (p(pick) per candidate), `policy` (the
one item to offer). `adapters.py` turns six public datasets (Last.fm, MovieLens, KuaiRand, Yambda, RetailRocket,
Amazon) into that world, for offline design tests only: nothing fitted on them goes to the venue. On Saturday the
laptop AI writes a ~50-line `adapt.py` for the venue's format, using these as worked examples.

**Run.** `cd ~/walk/datasets && python phase2/data/test_adapters.py --no-e2e` (109 checks, 1 s), then one real
conversion: `python phase2/data/adapters.py lastfm --raw phase2/data/fixtures/lastfm-1k_sample.tsv --out ~/walk/lastfm`

**On the day.** String ids → must be factorised to dense ints, and the id map kept, because the released responses
must be converted with the same map (diagnose and calibrate read our ids). Typed events: map play/replay → 1,
skip → 0 (SCENARIOS S15).

## 6. Safety-net rungs: `venue/agents/pop_agent.py` (r0), `venue/r0_stdlib.py` (r0lite) (3 min) — `marsellus/venue` ea7256f6

**What.** r0 offers every user the most-clicked item of the last 2 days; before it even reads the history it writes the
answer stored at build time (`pop.json`), so a valid file exists within a second. r0lite does the same with the Python
standard library only (no numpy, no polars), for a VM where nothing can be installed; it reads csv/tsv/jsonl, not parquet.

**Run.** First a practice market with our data in it, then the two rungs:
```bash
cd ~/walk/venue
python phase2/market/run_round.py init --market ~/walk/mk --from-synth ~/walk/synth --n-req 1000 --limit 60 --release all
bash venue/run.sh r0 ~/walk/mk/public ~/walk/subs --round 1 --limit 60                       # 1 s, CHECK PASS
VENUE_PY=$(command -v python3) bash venue/run.sh r0lite ~/walk/mk/public ~/walk/subs/r0lite --limit 60
```
**On the day.** r0 is submitted first in every round, before anything clever. Popularity is weak (solo chosen rate
0.14 vs 0.59 for lane A on synthetic data): it is insurance, not a strategy.

## 7. The default core: `venue/run.sh`, `venue/build.py`, `venue/agents/` (6 min) — `marsellus/venue` ea7256f6

**What.** `run.sh RUNG DATA OUT --round N --limit L` builds a self-contained submission folder ("bundle") named
`R{N}_{rung}_{commit}_{HHMM}` and then runs `check.sh` on it. `build.py` trains the model at build time and writes it in
native formats only (LightGBM text, numpy `.npz`, json; no pickles in a bundle), with `BUILD.json` (rung, data md5,
commit, timings, md5 per file). `gbdt_agent.py` is the shipped agent for r2 / mask / mnlclone / policy / calibrate: it writes the r0
answer first, then the last-click fallback, then upgrades users with lane A in the order of who gains most, so a
deadline cuts the users who matter least. `venue_offer.py` holds the helpers (fit, native export, rival heuristics,
calibration). Training is cached in `~/venue_work/ckpt` keyed by data + code md5, so a rerun after an SSH drop is free.

Rungs: `r0` popularity · `r1` co-click/CTR model + rival-aware MNL (`--fast` = re-offer last click) · `r2` lane A
best item · **`mask` = the default**: the r2 model, offering lane A's best item after masking the items this user
rejected or skipped from us (baked into the bundle at build time from `--feedback F`, our released responses; `--value-col COL`
maximises value × p) · `mnlclone` (switch rule: a clone/twin takes our best item, so offer the uncontested 2nd/3rd when
MNL credit says so) · `policy` r2 + MNL expected credit vs heuristic rivals · `calibrate` r2 + Platt/isotonic map
fitted on released responses · `learn` IPS bandit over offer rules · `r3`/`r4` NOT built (they build r2 and say so).
`mask` and `mnlclone` are ports of the market-v3 sweep code; `venue/test_parity.py` checks they pick the same offers.

**Run.**
```bash
bash venue/run.sh r2 ~/walk/mk/public ~/walk/subs --round 1 --limit 60        # 36 s (31 s training), CHECK PASS
bash venue/run.sh mask ~/walk/mk/public ~/walk/subs --round 1 --limit 60      # 7 s (reuses the r2 checkpoint)
bash venue/run.sh mask ~/walk/mk/public ~/walk/subs --round 1 --limit 60 --detach   # survives SSH drops; same command = status
cat ~/walk/vw/scores.tsv                                                      # one line per check
```
**On the day.** `BUILD FAILED` leaves the previous bundle untouched: ship r0, paste the error to the AI. Two builds at
once split the cores (it warns). Data with ≤ 3 days of history: lane A is near chance (AUC 0.50–0.57), ship r1. A `mask` build without
`--feedback` prints `WARN: mask == r2 (no feedback baked in)`: expected in round 1, a mistake from round 2 on. The mask is
baked at build time, so it works even if the venue passes no feedback at run time; rebuild each round (≈ 7 s, it reuses
the r2 checkpoint) to bake in the newest responses. `N_THREADS` caps every thread pool (LightGBM, BLAS, polars).
`--fast` retrains (different checkpoint), so it is not faster to build, only to run.

## 8. Lane A, the scorer inside r2: `phase2/offer/offer.py`, `serve.py` (6 min) — `marsellus/scorer-v2` 6984256a

**What.** Lane A learns 12-number taste vectors for items from who clicked what (a truncated SVD), describes each user
by the mean vector of their last 20 clicks, and shortlists ~50 candidates per user (their recent clicks, co-click
neighbours, nearest items by taste, popular filler). A LightGBM model then scores each candidate with 15 features
(taste affinity, repeat counts, co-click, item CTR) and the policy offers the top one. It is trained leak-free: the
features of the training rows only use clicks from before those rows. On synthetic data: AUC 0.75, solo chosen rate
0.59 vs 0.40 for "re-offer last click" (oracle 0.80). v2 adds typed heads (play/skip/replay), a new-item scorer and
objective switches; the extra feature groups failed the chosen-rate gate and are off by default.

**Run.**
```bash
cd ~/walk/scorer-v2
python phase2/offer/test_offer_v2.py                                                      # 1 s: toy objectives
python phase2/offer/serve.py fit --train ~/walk/synth/train.csv --model ~/walk/offer.pkl --lib lgb --device cpu \
       --requests-from ~/walk/synth/evaluation.csv --requests ~/walk/req.jsonl          # 80 s
python phase2/offer/serve.py serve --model ~/walk/offer.pkl --requests ~/walk/req.jsonl --out ~/walk/offers.csv   # 3 s
```
**On the day.** A GBDT refit with another seed changes 23–42 % of the picks: never compare two single fits, compare
seed bags (§12). `p` is a slate-context probability, not a calibrated acceptance rate: calibrate on round-1
responses before using it in any rival-aware formula.

## 9. The GBDT template: `toolkit/gbdt.py` (2 min) — `marsellus/scorer-v2` 6984256a

**What.** One `fit()` for LightGBM, XGBoost and CatBoost with early stopping, bagging, save/load and an automatic
fallback chain: CatBoost GPU → XGBoost GPU → LightGBM CPU (the order measured on the H100). Any GPU failure falls through
to the next, logged as `[gbdt] ... failed ... trying`.

**Run.** `cd ~/walk/scorer-v2 && python toolkit/test_gbdt.py` (14 s). On a box with only LightGBM, the lgb checks PASS
and the very last assertion fails (it expects a GPU entry in the auto chain, which needs catboost or xgboost
installed): that failure is the test, not the code.

**On the day.** The PyPI LightGBM wheel has no CUDA; that's expected and r2 trains on CPU in seconds at Phase 1 size.
Don't debug GPU builds mid-round.

## 10. Inference under a time limit: `toolkit/anytime.py` (3 min) — `main` 6fb9519d

**What.** Writes a cheap answer for every user first, then upgrades chunks with better stages while time is left, each
time replacing the output file atomically. If the process is killed at the limit, the file on disk is complete and
holds the best answers so far. The venue agents use it with a value order (the users who gain most go first).

**Run.** `cd ~/walk/main && python toolkit/test_anytime.py` (14 s; includes a SIGKILL-mid-run test)

**On the day.** The limit includes imports and model load. `check.sh` passes only at ≤ 0.5 × the limit because the
organisers' VM may be slower than ours.

## 11. The pre-flight check: `venue/check.sh` / `check.py` (3 min) — `marsellus/venue` ea7256f6

**What.** Before any submission: lists every file and refuses data files, pickles, symlinks, syntax errors and absolute
paths; writes `MANIFEST.md5`; then runs a COPY of the bundle in a fresh process with an empty environment, no GPU, no
network, from another directory, killed at the limit, with an audit hook that fails the check if the agent opens any
file outside its folder and inputs. Verdict: PASS (on time at ≤ 0.5 × limit, every user answered, ≥ 90 % got the
model's offer), WARN, or FAIL; one line goes to `scores.tsv`.

**Run.** `bash venue/check.sh $(ls -td ~/walk/subs/R1_mask_* | grep -v partial | head -1) --limit 60 --n-req 20000` (11 s at 20k requests)

**On the day.** WARN "network could not be isolated" is fine (Ubuntu restricts user namespaces). WARN for time or model
share → `--fast` or the rung below. Use `--n-req` with the real request count before round 4.

## 12. The practice market: `phase2/market/` (6 min) — `marsellus/market-v3` 6b5496a2

**What.** A fake marketplace to rehearse rounds: `sim.py` is the listener (the Phase 1 softmax with a no-choice option),
`rivals.py` the opponents (popular, re-offer-recent, co-click; v3 adds bots, lane A clones and an exact twin),
`run_round.py` runs a round exactly like the venue (subprocess, time limit, SIGKILL, releases responses), `agents/` are
ready-made strategies, `eval_policies.py` and `sweep.py` run many worlds. The v3 sweep (23 worlds, select and confirm
seeds) picked the default: **`laneA_mask`** = lane A's best item, minus items this user already rejected from us. It is
best or tied in median and close to best in the worst case; the learner never beat it at ~1000 requests per round.

**Run.**
```bash
cd ~/walk/market-v3
python phase2/market/test_market.py --tmp ~/walk/mtest                     # 43 s: 57 passed
python phase2/market/run_round.py init --market ~/walk/mk2 --from-synth ~/walk/synth --n-req 1000 --limit 60
mkdir -p ~/walk/msubs && cp -r phase2/market/agents/baseline ~/walk/msubs/r1 && cp phase2/market/agents/offerlib.py ~/walk/msubs/r1/
python phase2/market/run_round.py round --market ~/walk/mk2 --round 1 --sub us=$HOME/walk/msubs/r1   # prints the share table
```
**On the day.** These numbers are our assumptions about the world, not predictions of our score; only the mechanisms
transfer (e.g. masking beats plain argmax against copies of our own model). With release=own and split credit a
collision is invisible.

## 13. Reading round 1: `venue/diagnose.py` (5 min) — `marsellus/diagnose` 0393e3ab (unreviewed, being reworked)

**What.** Takes the released responses and prints one screen: (1) no-pick rate, (2) a user-model fit, (3) position
effect, (4) collisions and which credit rule fits them, (5) which model family best predicts the simulator's picks,
(6) the noise floor (2 SE per round), then a `WORLD: ... -> POLICY SETTING: ...` line. Under 2 minutes at 100k
responses. **How to use it:** it moves us off `mask` only on strong evidence that needs no calibration (a collision
rule seen in other agents' rows, a twin offering our best item, a family that clearly out-predicts lane A, all beyond
2 SE). Any verdict with `?` or "not certain" means stay on the default. It does not reliably tell the user models
(U1/U2/U3) apart, so the user-model line never decides alone; the version being reworked makes `?` → default explicit.

**Run.** Submit the mask bundle to the practice market from §6, then diagnose its released rows:
```bash
cd ~/walk/venue && B=$(ls -td ~/walk/subs/R1_mask_* | grep -v partial | head -1)
python phase2/market/run_round.py round --market ~/walk/mk --round 1 --sub us=$B --cores 2
python ~/walk/diagnose/venue/diagnose.py ~/walk/mk/released/us --model $(ls -t ~/walk/vw/ckpt/model_*-fast0.pkl | head -1) \
       --requests ~/walk/mk --data ~/walk/mk/public                          # 5 s; split credit, laneA best, 2 SE 0.04
```
Self-test: `cd ~/walk/diagnose && python venue/test_diagnose.py --quick`. At 0393e3ab it ends `DIAGNOSE TEST FAIL (1
failed checks)`: with own-only feedback it calls a U3 world wrong; that is exactly why a user-model verdict never moves us.

**On the day.** Point it at ONE copy of the release: our harness's `released/` holds four copies of the same rows under
release=all, and reading all of them reports collisions = 1.000. `--model` wants the training checkpoint `.pkl`
(bundles hold native files). Ignore a `do:` line suggesting `policy`/`calibrate`: the sweep says neither beat
laneA_mask. `--refit-out` writes `model.pkl`, which `run.sh --from` cannot read.

## 14. The gate: `toolkit/valid.py`, `phase2/offer/gate_policy.py` (4 min) — `main` 6fb9519d / `marsellus/scorer-v2` 6984256a

**What.** The Phase 1 rule that stopped us shipping noise: write the change and its pass rule BEFORE looking
(`preregister`), split users into select / confirm halves by a stable hash, bootstrap by user, require P(better) ≥ 0.85
on both halves and a gain ≥ 2× the noise cost of an extra column (`gate`, `noise_cost`). Since 9 Nov the deciding
metric is the **paired chosen rate with a 3-seed bag**, not AUC (AUC went up while the chosen rate didn't);
`gate_policy.py` implements that.

**Run.** `cd ~/walk/main && python toolkit/test_valid.py` (13 s)

**On the day.** Nothing ships without a pre-registered gate, and the builder never reviews their own change (the laptop
AI gets the diff, the check output and the gate result). After ~15 straight failures, stop tweaking and audit.

## 15. Overnight tools: `phase2/policy/` (3 min) — `winston/ope-solver` faa3bd6f

**What.** `ope.py` estimates how a different policy WOULD have scored on the logged responses (IPS, SNIPS, DR, with
standard errors); `solver.py` assigns one offer per user with a cap per item (if items have supply limits). Measured
lesson: at ~1000 requests per round the estimators are honest but too noisy to rank alternatives; "keep the best arm"
was right 71 % of the time. Switch only on gaps ≥ 0.1.

**Run.** `cd ~/walk/ope-solver && python phase2/policy/test_policy.py` (21 s, ALL PASS)

**On the day.** Only useful overnight, and only if the responses may leave the VM (readiness A1) or you run it there.

## 16. Not in the default ladder: `phase2/sasrec/`, `toolkit/slatenet.py`, `toolkit/distill.py` (3 min)

**What.** SASRec (`marsellus/sasrec-v2` a2254002) is a small transformer that reads a click history in order and predicts
the next click; it also has a numpy-only inference path. The A+B blend with lane A gave a small gain that FAILED its
pre-registered gate, so it is out of the ladder unless it passes on real sequence data. `slatenet.py` is a slate-softmax
network template; `distill.py` trains a small fast copy of a slow model for anytime stage 0. Both are templates.

**Run.** `cd ~/walk/sasrec-v2 && python phase2/sasrec/test_sasrec.py --smoke` (170 s on CPU; needs torch);
`cd ~/walk/main && python toolkit/test_slatenet.py`.

**On the day.** Use fp32 on the H100 (bf16 was slower and worse). `import torch` costs 1–3 s of the time limit in a
fresh process, so a torch path needs the numpy export.

## 17. The dress rehearsal: `rehearsal/` (2 min) — `main` 6fb9519d

**What.** `make_rounds.py` cuts a labelled Phase 1-format file into 4 timed rounds with the answers hidden;
`score.py` scores a submission the way we expect the venue to (hard limit, only finished rows count);
`example_submission/` is a minimal anytime submission (CTR stage 0 + LightGBM). It practises the click-prediction
format (S5); the offer format is practised in `phase2/market` (§12).

**Run.**
```bash
cd ~/walk/main
python rehearsal/make_rounds.py --train ~/walk/synth/train.csv --out ~/walk/rdata --sample-users 0.25 && python rehearsal/make_rounds.py --out ~/walk/rdata --release 1
python rehearsal/example_submission/train_baseline.py --train ~/walk/rdata/round1/train.csv --out ~/walk/subs/ref1   # 22 s
python rehearsal/score.py ~/walk/subs/ref1 --round 1 --data ~/walk/rdata --cores 2                                   # AUC 0.54
```

---

## Known gaps to fix or accept before Saturday (found while writing this, 9 Nov)

1. **`run.sh diagnose` does not exist on `marsellus/venue`**; `marsellus/diagnose` branched before the venue race fixes
   and a merge conflicts in `venue/run.sh` and `venue/test_e2e.sh`. The cheat sheet calls `$PY venue/diagnose.py`,
   which works once that file is in the release tarball (tested on ea7256f6 + diagnose.py, synthetic data).
2. **`diagnose.py --model` expects `model.pkl`; venue bundles hold native files.** Workaround in the cheat sheet: the
   training checkpoint `~/venue_work/ckpt/model_<history md5>-...-fast0.pkl` (tested). `--refit-out` output cannot be
   shipped with `--from` (needs `model_meta.json`).
3. `venue/test_diagnose.py --quick` fails 1 check at 0393e3ab (U3 world, own-only feedback, user model wrong).
4. `mask` needs the venue harness to hand our released feedback to the agent at run time (`--feedback`); if it does
   not, `mask` = `r2` and masking would need the feedback file shipped in the bundle (check.sh refuses data files today).
5. `toolkit/test_gbdt.py` fails its last assertion when neither catboost nor xgboost is installed (§9).
6. SCENARIOS §0b still says "ε ≤ 3 % in round 1"; §1 and ROUNDS §C2 say exploration is optional, not default. The
   cheat sheet follows §1 (no exploration by default).
