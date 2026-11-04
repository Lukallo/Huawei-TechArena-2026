# Fable round 2 brief (2026-11-04): one more real step before 23:59 UTC tonight

Paste this into a fresh Fable session started in the repo folder
(`C:\Users\Adarsh Arun\Downloads\Huawei-TechArena-2026`).

---

You're the outside expert for team Learn2RecSmartly in Huawei TechArena 2026, Phase 1: click prediction on synthetic
recommendation data, ranked by **global ROC AUC on a private split**. You were here before. Your round 1
(`docs/R5_LOOP/FABLE_ROUND1.md`) proposed H1: rebuild the public Russ-YANG/hw_comp WALS + LightGBM pipeline as a
decorrelated lineage. **It was the biggest step of the competition, +0.00145 on the board, carried 1:1.** We want a
second one.

**Deadline: 23:59 UTC tonight.** Anything you propose has to be gated and built in about 12–14 hours on a 16 GB / 8-core
Windows machine, plus a teammate's server (about 400 GB RAM, via `agent-exchange/BOX_JOBS.md`).

**Where we are:** public **#15 at 0.832783**. That's +0.000035 over #16, so effectively tied on the private split.
#14 is 0.832845, #13 0.833014, and the top is 0.8347. access-1 jumped +0.003 to 0.8342 in one upload yesterday,
and several teams have made one-step jumps to about 0.833–0.8345. Something structural still exists that we don't have.

**Read first (selectively; the files are large):**
1. `git fetch origin && git log origin/main --oneline | head -40`, then read from `origin/main`:
   - `docs/LOOP_CLAIMS.md`: about 190 lines; every idea the four team loops tried since 1 Nov, with numbers. **This is
     the dead list. Do not propose anything on it unless you explain why it was tested wrongly.**
   - `leaderboard/live.md`
   - `agent-exchange/README.md` and the latest notes
2. On branch `adarsh-p-p-pushed-that`: `docs/R5_LOOP/README.md` (the ledger at the top), the top banners of
   `docs/R5_LOOP/RESULTS.md`, `docs/R5_LOOP/FABLE_ROUND1.md`, `docs/R5_LOOP/SONNET_IDEAS3.md`, `INSTRUCTIONS.md`.

**What we know is true:**
- Our validation (VAL_DAY=4: each user's first event after a day-4 cutoff) carries over to the board 1:1.
- **The simulator** has three parts: user taste on a sphere; a taste-blind exposure sampler (about 20 item groups,
  with a per-user mix) whose affinity shifts clicks; and a per-user no-click propensity.
- The blend's gains have come from *decorrelated lineages*. Seeds, recalibration, stacking and features tuned on the
  same lineage are all exhausted.
- **The current best** is a combo blend (`combo13`–`combo15` on main) of:
  - our exposure families;
  - the Russ-YANG lineage, with exposure columns inside it (`rgxe`) and its gen_p (`rggen`);
  - Luka's signed-ALS / L14 heads;
  - Nihal's A2 and F24 families;
  - small has-click offsets (R102).

**Your job:**
1. Find **one step worth ≥ +0.0005 on the private AUC** that isn't on the dead list. Think about what the
   teams at 0.8335–0.8347 likely have that we don't. Rank 3–5 hypotheses with a mechanism, the evidence for each, and
   a **cheap test under 30 min** on cached validation files (the aligned pool is
   `agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip`; more families are on the `box-results` release).
2. Run the cheap tests yourself, under 2 GB RAM, and report the numbers.
3. For any test that passes, write a **build spec that fits in tonight's time:** exact commands, peak RAM, whether it
   should go to the box, and the expected gain. The team's coordinator (Claude Code, Opus) builds it and runs the gate.

**Rules:**
- Leak-free: labels and impressions strictly before each row's cutoff, plus the row's own slate.
- No other team's prediction files. Rebuilding public code as our own model is fine.
- No uploads. No git writes except your own file `docs/R5_LOOP/FABLE_ROUND2.md`.

Write everything to `docs/R5_LOOP/FABLE_ROUND2.md`, and finish with a 10-line summary in chat.
