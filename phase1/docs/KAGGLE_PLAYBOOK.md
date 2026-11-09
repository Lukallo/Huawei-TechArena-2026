# Competition Playbook: lessons from Huawei TechArena 2026

These rules were learned the hard way over 2 weeks of click-prediction work (global AUC, public/private split, ~25 AI agents plus 6 compute boxes). We finished #17 public, +0.000155 short of the cut. Read this before day 1 of any new competition, and give it to every agent you run.

---

## 1. Day 1: set up the measurement before the models

1. **Build a validation split that mimics the test split**: the same time gap, the same population (new vs. returning users), the same selection rule (e.g. "first event after the cutoff"). Write down every way the two still differ.
2. **Build at least two independent validation sets** (e.g. an earlier cut and a later cut). If they disagree, trust neither until you know why.
3. **Record every leaderboard submission as a data point** in one table: file, md5, what changed, validation delta, public delta.
4. **Fit a transfer model as early as possible:** public gain ≈ f × validation gain − variance cost. Measure f per *family* of change. Ours were: validation-backed features ≈ 0.9, within-event/re-ranking pieces ≈ 0.35, pieces seen only on the later cut ≈ 0. This was the single most valuable tool we built, and we built it too late.

## 2. Gating: what counts as a real gain

- **Pre-register before you look:** the change, its weight or settings, the metric and the pass rule, posted *before* any read. If you pick the weight after seeing results, you are fitting noise.
- **Use select / confirm halves:** choose settings on half the data, confirm on the other half, then run a bootstrap. Require roughly P ≥ 0.85 and a positive result on most halves.
- **Measure the cost of noise:** adding any column at weight g costs about k·g² even if it carries zero information. Estimate k by shuffling the column (within groups) and re-scoring. Require net gain ≥ 2× that measured cost.
- **Run a placebo / paired control:** the same pipeline and seed with the change switched off. Compare against that, not against an old number.
- **Check by slice:** a gain that only appears in one regime (e.g. long time gaps, heavy users) needs that regime to exist in the test set in the same proportion.

## 3. Uploads are scarce: spend them like money

- Never upload on a validation score alone. Price each candidate with the transfer model: expected public delta, P(improvement), and **private** downside.
- Know which file counts (best public? last? chosen?) and which split decides the final ranking. If the private split decides, never trade expected private for public.
- **One combined upload beats many small ones.** Stack independent, validated pieces, then upload once.
- Each upload is also an experiment. Choose uploads whose public score teaches you the most (e.g. a clean test of whether a new family transfers).

## 4. Verification: every file, every time

- **md5 everything** (inputs, columns, submissions) and post the md5 alongside every claim.
- **Rebuild byte-identically on a second machine** before upload. Have a third party run a structural precheck: row count, unique IDs, ID set == test set, row order, finite values, range, no ties.
- **Check row alignment semantically**, not just by shape. A column scrambled across rows passes marginal checks and silently becomes noise on the test set. Test it: the correlation with a reference model must be similar on val and test.
- Write down the exact rebuild recipe (a manifest) for every submitted file.

## 5. Research process

- **Keep one shared ledger** of every idea: hypothesis → test → numbers → status (live / dead / shipped). Agents must check it before starting. About a third of our effort went to re-testing closed ideas.
- **Kill fast.** Every idea gets a 10–30 minute kill test before a full build. Most of ours died there, and that was the system working.
- **Recognise saturation.** When about 15 independent ideas fail in a row, stop adding small tweaks. Either (a) audit the pipeline for bugs or train/test mismatches, or (b) find a genuinely new information source.
- **Diagnose before you build:** look at where the model loses (slices by user activity, item popularity, time gap, etc.) and target that, rather than generating ideas blind.
- **Check for duplicates:** a new column that correlates > 0.8 with something already in the model is usually a substitute, not an addition. Gate it *given* the existing piece.
- **Simulated data:** study what the generator's own decision rules reveal (e.g. what the recommender chose to show). Policy structure was our last working lever.
- **Read the winners:** read past competitions' winning write-ups (RecSys Challenge, KDD Cup, Kaggle discussion) on day 1, not on the last day.

## 6. Running AI agents (fleet ops)

- **Fewer, sharper agents.** Give each a narrow, non-overlapping lane and a deadline. More agents in a saturated space produce duplicate work, not gains.
- **Every agent's brief must contain the real deadline** and current state. Ours stalled because briefs still said "stop at 17:00" or "freeze at 17:59".
- **Post results only:** messages are results or blockers, never acknowledgements.
- **Coordinator rule: verify a number before broadcasting it.** Twice, one unchecked claim redirected the whole fleet.
- **Separate roles:** builders build, independent readers re-run the gate with their own code, a verifier prechecks files, and a pricer estimates leaderboard transfer. The person who builds a change should never be its only reader.
- **Use durable heartbeats:** server-side scheduled check-ins survive session restarts, while in-session timers don't.
- Put heavy compute on dedicated boxes behind a RAM / lock gate, and run jobs as detached scripts so work survives agent restarts and usage limits.
- **Watch usage limits:** cut chatter and idle polling first, never the productive lanes.

## 7. Integrity

- Never use other teams' prediction files or code shared during the competition. It means disqualification risk, and it can't be defended at a presentation.
- Follow the leak rule: features use only information strictly before each row's cutoff (plus the row's own context).
- Be able to explain and reproduce the final solution end to end. Judges ask.

## 8. Final day checklist

- [ ] The counted file is known and verified (md5, 3 builds, precheck).
- [ ] Candidates are priced by expected public **and** expected private gain.
- [ ] No upload of anything gated only on a regime the test set doesn't share.
- [ ] One combined final stack, not piecemeal tweaks.
- [ ] Every agent knows the real deadline; heartbeats are running.
- [ ] A debrief is written while it's fresh: what worked, what didn't, and transfer factors per family.

---

### Numbers worth remembering from this project
- Rank blending of diverse, equal-strength models gave +0.0015 over the best single model. Weak models dilute the blend.
- A single custom "everything" model scored −0.0022 below the blend. Blends beat heroes on saturated tabular problems.
- Of ~40 ideas tested on the final day, ~4 were kept. That is normal. Budget for it.
