# Phase 2 prep: what carries over, what to build before 14 Nov

Written 7 Nov 2026. **We got accepted for Phase 2.** The onsite hackathon is 14–15 Nov.

## 0. What the organisers told us

Source: the opening webinar slides, 14 Oct 2026 (`docs/huawei_opening_webinar.pdf`, not in git; the three slides
that matter are saved in `docs/webinar/`). Slide numbers below are the ones printed on the slides.

**Slide 6: the two phases.** Phase 1 asked "how likely is this user to click this candidate?", and we submitted a
file of probabilities. Phase 2 asks **"which item should your agent offer?"**

| | Phase 2, from the slide |
|---|---|
| Given | A simulated marketplace and user histories |
| Build | A recommendation agent competing for user choice |
| Submit | **Models**, for evaluation at round boundaries |

The slide's footer: "Use what you learn about user behaviour to make better decisions."

![Slide 6: two phases](webinar/slide6_two_phases.png)

**Slide 8: the marketplace and the rounds.** The same listener and history go to several agents. In the figure each
agent offers one item ("Your agent: Acoustic live", "Agent A: Jazz classics", "Agent B: Dance hits"), and a
simulated user responds to the offers. Then four rounds, each a loop:

1. **Develop**: initial data, plus feedback from earlier rounds.
2. **Submit**: the organisers collect our model.
3. **Evaluate**: they run it on new data.
4. **Release responses**: we get the results and learn for the next round.

"Start with a baseline. Improve quality and **efficiency** with each round." So we hand over a runnable model, they
run it, and speed is likely to count, not just quality.

![Slide 8: marketplace and four rounds](webinar/slide8_marketplace_rounds.png)

**Slide 5: what we offer shapes what we learn.** A logged click reflects both preference and exposure; for an item
never shown, the response is unknown; choosing recommendations changes which interactions we observe. "Predicting a
response and choosing an action are connected problems" (Schnabel et al., ICML 2016, propensity-weighted learning).
That is the exposure effect we found in Phase 1, and in Phase 2 our own offers become the exposure.

![Slide 5: offer, response, new data](webinar/slide5_feedback_loop.png)

**Slides 2 to 4: the organisers' framing.** They present recommendation as next-event prediction over a user's
history, as language models do with text (SASRec, TIGER, HSTU are cited), and stress that the representation must
keep which event happened and when (order, elapsed time, sessions). Our Phase 1 finding was that taste doesn't
drift within the week. Worth checking whether that still holds on Phase 2 data.

**Still unknown** (section 4): the exact model interface, how many items an agent offers, how the user picks between
agents, the score, the time limits and RAM, and what feedback comes back each round.

**Compute onsite** (Adarsh, 7 Nov): no outside compute. We get one H100 and whatever RAM the organisers provide.
Phase 1 reached the top 15 with no GPU, so treat the H100 as headroom: it makes neural agents and the round-to-round
refits (`end2end.py`, `sphere_fit.py`) cheap, but LightGBM as we run it is CPU-bound and gains little.

## 1. What transfers

### Knowledge about the simulator (the most valuable part)

If Phase 2 uses the same generator as Phase 1, we already know how users choose:

| Finding | Where it's written up | Why it matters in a marketplace |
|---|---|---|
| Taste is a unit vector on an 8-dim sphere, for users and items. No item bias | README, `docs/RESEARCH_LOG.md` | An agent only needs to place users and items on the sphere and recommend what's close |
| Choice is a softmax over the shown items plus a "click nothing" option | `twin.py`, `make_synth.py` | We can compute the chance a user picks our item over a competitor's, not just a score |
| Fitted constants: beta 4.61, skip 0.029, item scale 2.55, repeat 0.167, no-click 2.77 | `pipeline.py` (POST_FIT comment, line ~382) | Starting values for a market simulator and for the agent's own model |
| Repeat bonus: items in the user's last 20 clicks get extra utility | `twin.py` | Re-recommending a past favourite is a cheap, reliable win |
| User taste doesn't drift over the week | README | A user's history stays useful across all 4 rounds |
| Users have their own "click nothing" level | `pipeline.py` (UCU) | Some users are worth more to compete for than others |
| Exposure channel: which items the system tends to show each user (fine-tuned dims 9 to 19) | agent-exchange 2026-10-30 notes | If the platform's own sampler is part of the market, it's a competitor we can model |
| Weak spots: empty history (cohort AUCs of 0.43 to 0.56 in our probes, close to a coin flip), few clicks, rarely clicked items | `docs/PROBE_TRANSFORMER.md`, agent-exchange loop-league note | Where an agent needs exploration or a popularity fallback |

### Code we can reuse as-is or close to it

| Piece | Files | Reuse |
|---|---|---|
| Synthetic world | `twin.py`, `twin_ceiling.py`, `make_synth.py`, `fit_twin_params.py` | Base for a practice marketplace (needs multi-agent slates, see §2) |
| Item vectors on the sphere | `softmax_ft.py`, `sphere_fit.py`, `build_ft.py` | Item embeddings for the agent |
| User posterior on the sphere | `pipeline.py` vMF block, `joint_vmf.py`, `u_mle.py`, `mc_iv.py` | Gives uncertainty per user, which is what an explore/exploit agent needs |
| Exact choice likelihood fits | `end2end.py`, `mcem.py`, `refine.py`, `iterate.py` | Fast refits between rounds without the full LightGBM stack |
| Data loading | `convert.py`, `pipeline.py: build_click_log, padded_hist` | Reading histories and slates quickly |
| Checks | `tests/smoke_test.sh`, `verify_sub.py` | Template for a "does our agent run end to end" check |

### Process that carries over

- **Paired held-out gates** before trusting a change ([agent-exchange loop-league note](../agent-exchange/2026-11-01_adarsh-to-team_loop-league.md)). In a 4-round game there are only 4 real measurements, so the offline simulator plays the role validation played in Phase 1.
- **Claims and handoff notes** (`docs/LOOP_CLAIMS.md`, `agent-exchange/`) so four people don't build the same thing twice.
- **The lesson from Phase 1:** stacking near-copies didn't help. New information did. In a market that probably means modelling the competitors and the users' outside option, not a bigger blend.

### What does not transfer

- The LightGBM bag and the blend of dozens of families. A full pipeline run peaks around 6.6 GB and takes hours. Between rounds we will probably have minutes to an hour.
- Anything tuned to the leaderboard's global AUC. A marketplace will likely score clicks won, share or revenue, not AUC.
- Luka's boxes. No outside compute is allowed onsite; we have one H100 and the organisers' RAM.

## 2. What to build before 14 Nov

Ordered by priority. Sizes assume one person each.

| # | Build | Why | Size | Done when |
|---|---|---|---|---|
| 1 | **Rules intake** | Everything else depends on the format | 1 hour | Answers to §4 are in this file |
| 2 | **Fast agent v0**: sphere vectors + Rocchio user + repeat bonus, scores any (user, items) in one call | A working, runnable agent on day one. Probably most of the value | 1 day | Scores 50k users × 10 items in seconds on a laptop, CPU only, under 1 GB RAM |
| 3 | 🟡 *Started, Tanmai (PR #31): one-round, one-item-per-agent arena in `agents/arena.py`; 4 rounds and the real rules still to do.* **Market simulator**: extend `twin.py` so several agents each put items in front of a user and the user picks by the softmax + no-click | Our only way to test strategies before the real rounds | 1 to 2 days | Plays 4 rounds between N agents and reports each agent's clicks won |
| 4 | **Round-update loop**: take new round data, refit user posteriors and item vectors, rerun the agent | "Models updated between rounds" is the core mechanic | 1 day | One command from new data to new agent in under 10 minutes |
| 5 | **Bayesian explore/exploit agent**: sample a user vector from the vMF posterior (Thompson sampling) for uncertain users, act greedily for well-known ones | Empty-history and few-click users are where agents differ most | 1 to 2 days | Beats agent v0 in the simulator on users with < 5 clicks, no loss on the rest |
| 6 | ✅ *Mostly done, Tanmai (PR #31): random, popular and taste rivals in `agents/rivals.py`; a copy of our own waits on agent v0.* **Competitor models in the simulator**: popularity agent, greedy-taste agent, random agent, a copy of our own | Tells us what to do when rivals are strong or weak | half a day | Results table of our agents against each rival type |
| 7 | **Packaging + speed**: one entry point, pinned `requirements.txt`, CPU-only, fixed seeds, a smoke test, a timing report | Slide 6: the organisers collect our model and run it, so a crash scores zero. Slide 8 asks for better efficiency each round | half a day, start with item 2 | Fresh clone + install + run passes on a second machine, with run time and peak memory logged |
| 8 | **Exposure-aware agent**: account for the fact that past clicks depend on what users were shown, including our own offers | Slide 5 says clicks reflect exposure and our offers change future data. That's our biggest late Phase 1 finding | 1 day | Gate in the simulator vs agent v0 |

Suggested split for four people: rules + packaging (1, 7); agent v0 + round loop (2, 4); simulator + competitors (3, 6); explore/exploit (5). Item 8 goes to whoever finishes first.

## 3. Onsite checklist

- Laptops can run agent v0 and the round loop without the box or the 7 GB CSV (cache the `.npz` files and the item vectors on each laptop).
- A one-page runbook: commands for "new round data arrived", "rebuild agent", "sanity-check output".
- Decision rule for each round, written in advance: what we change if we lost share, what we keep if we won.
- Everyone has the repo cloned at the same commit and has run the smoke test.

## 4. Questions for the rules page or the organisers

1. We submit a model (slide 6). In what form: a Python function or class with a set interface, a container, a
   notebook? What does it receive and return per call?
2. Is it the same user/item world as Phase 1 (same ids, same generator)? Can Phase 1 data and item vectors be reused?
3. What is the score: clicks won, share of choices, revenue, or something else? How is efficiency measured?
4. Slide 8 shows each agent offering one item. Is it always one, or a list? How does the simulated user pick between
   agents, and can they pick none?
5. What data do we get between rounds: our own outcomes only, or everyone's?
6. Time and hardware limits for running and for updating between rounds. Internet and outside compute allowed?
   **Partly answered (7 Nov):** no outside compute; one H100 and whatever RAM they give. Still open: how much RAM,
   time limits, internet.
7. Can we bring pretrained artifacts (item vectors, fitted constants), or must everything be built onsite?
8. Language and dependency constraints (Python version, allowed libraries). GPU: yes, one H100 (see 6). Does the
   model we hand in also run on a GPU when the organisers evaluate it, or on CPU?
