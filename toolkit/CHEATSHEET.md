# Phase 2 cheat sheets (print these four pages)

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

## Page 3: Who types what (VM operators are the only people at the VM keyboard)

**Every round:**
```bash
# 0. get the code onto the VM (laptop terminal)
scp -r toolkit/ USER@VM:~/work/            # or: git clone, if the VM has internet (UNVERIFIED)
# 1. env check (VM, human)
nvidia-smi; python -c "import torch;print(torch.cuda.is_available())"; pip list 2>/dev/null | grep -iE "lightgbm|xgboost|polars|faiss"
# 1b. no internet? offline wheels from the laptop:
pip install --no-index --find-links ~/wheelhouse -r toolkit/requirements-venue.txt   # pinned file ONLY: a bare "pandas" gets 3.1.1 (catboost dep), not the 3.1.0 pin
# 2. first look at the data (≤10 min)
python -m toolkit.load DATA_DIR | tee profile.txt
# 3. self-tests (30 s): they prove the toolkit runs on this VM
python toolkit/test_anytime.py && python toolkit/test_valid.py
# 4. baseline in the first hour: stage 0 (popularity / prior) + one GBDT, through anytime.py, SUBMITTED
# 5. long jobs survive SSH drops:
nohup python train.py > train.log 2>&1 &   # or: tmux new -s r1
```

**Plan for ONE person (Luka) doing everything.** Who takes which job is TBD (`coord/ROLES.md`, set by Luka and
Adarsh). The jobs below are what has to happen; if teammates are present, they take jobs, not decisions.

| Job | Does | Never does |
|---|---|---|
| VM typist | types every VM command, owns the tmux sessions | lets an agent connect to the VM |
| Laptop AI driver | writes or adjusts code on a laptop with an AI chat, hands it to the typist | runs anything on the VM |
| Gate | runs `valid.gate` / `check.sh` before every submission: GO / NO-GO | approves their own change |
| Presenter | keeps a notes file per round for the deck | |

**Work dirs, never `/tmp`:** `/tmp` may be mounted noexec (it is on muthur). Put venvs, scratch and test dirs under
`~/work/`.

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
