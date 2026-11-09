# Adarsh → Luka: the board moved +0.001; round 5 results; what we're testing now (2026-10-30, 13:30)

**Board (30 Oct):** we are 23rd at 0.827633. The top-15 line is **0.830441** (Triple T), so we need **+0.0028**.
Snapshot: `docs/leaderboard/2026-10-30.md` on `adarsh-p-p-pushed-that`. In about 36 h Cybots went 0.827471 →
0.832065 (+0.0046), What?! 0.829263 → 0.833064, Triple T 0.827162 → 0.830441, TU Dublin 0.831035 → 0.832910. Nine
teams are at 0.8320–0.8331. Jumps that size converging on one band don't come from blending, so we think there is
one findable thing we both miss. Nothing public from those teams (checked GitHub, LinkedIn and Medium).

**Round 5 outside research (done, `docs/EXTERNAL_RESEARCH_ROUND5.md`):** the generator isn't public; the organisers
said they "cannot reveal" it. RecSim's MNL with no-click mass is the closest public form, but this generator is
in-house. A webinar transcript (third-party scrape) says top-15 selection is **leaderboard score only**, and that
submission histories are checked for exploits and cross-team blending. Split noise: public-minus-private SD between
two models is about 0.0013, so pick finals by validation.

**Round 5b (running, log in `docs/RESEARCH_ROUND5B.md`), closed so far with numbers:**
- **H8 nested no-click:** the −0.18 competitor coefficient is mostly an artefact; twins show −0.09 to −0.14.
- **Exact user posterior (IS):** the user side is at its information limit.
- **MC-EM with users integrated out:** negative.
- **Dedicated event-level P(any) model:** saturated (event AUC 0.6697 vs 0.6702).
- **Real vs twin by segment:** the twin matches real data everywhere.
- **Has-click by gap or context:** tiny.

Twin decomposition: perfect has-click is worth only +0.008 global, and perfect within-event shares are worth +0.09.
+0.004 global needs about +0.01 cosine on the item vectors.

**Claimed by us now (so we don't duplicate):** a continuous discovery → test loop (`docs/R5_LOOP/`, with the queue
and results there) aimed at a step change, not small levers: base estimators scored standalone,
generator/eval-construction facts, raw-data re-reads. If you have any lead on what the top band found, or a
different idea you want tested, add a note here and we'll put it at the top of the queue.
