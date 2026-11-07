# Phase 2 prep: what carries over, what to build before 14 Nov

Written 7 Nov 2026. **We got accepted for Phase 2.** The onsite hackathon is 14–15 Nov.

**What we know about Phase 2** is one line from the opening webinar ([RESEARCH_LOG.md §6](RESEARCH_LOG.md)):
a simulated marketplace where agents compete for user choice over 4 rounds, with models updated between rounds.
We don't know the submission format (code run by the organisers, or data in and outputs back each round), the
time budget, the hardware, or what an agent outputs (scores, a ranked slate, a fixed-size slate). Section 4 lists
the questions to answer from the rules page behind the team login. Until then, build things that work under
either format.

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
- Luka's box, unless the rules allow outside compute onsite.

## 2. What to build before 14 Nov

Ordered by priority. Sizes assume one person each.

| # | Build | Why | Size | Done when |
|---|---|---|---|---|
| 1 | **Rules intake** | Everything else depends on the format | 1 hour | Answers to §4 are in this file |
| 2 | **Fast agent v0**: sphere vectors + Rocchio user + repeat bonus, scores any (user, items) in one call | A working, runnable agent on day one. Probably most of the value | 1 day | Scores 50k users × 10 items in seconds on a laptop, CPU only, under 1 GB RAM |
| 3 | **Market simulator**: extend `twin.py` so several agents each put items in front of a user and the user picks by the softmax + no-click | Our only way to test strategies before the real rounds | 1 to 2 days | Plays 4 rounds between N agents and reports each agent's clicks won |
| 4 | **Round-update loop**: take new round data, refit user posteriors and item vectors, rerun the agent | "Models updated between rounds" is the core mechanic | 1 day | One command from new data to new agent in under 10 minutes |
| 5 | **Bayesian explore/exploit agent**: sample a user vector from the vMF posterior (Thompson sampling) for uncertain users, act greedily for well-known ones | Empty-history and few-click users are where agents differ most | 1 to 2 days | Beats agent v0 in the simulator on users with < 5 clicks, no loss on the rest |
| 6 | **Competitor models in the simulator**: popularity agent, greedy-taste agent, random agent, a copy of our own | Tells us what to do when rivals are strong or weak | half a day | Results table of our agents against each rival type |
| 7 | **Packaging**: one entry point, pinned `requirements.txt`, CPU-only, fixed seeds, a smoke test | If organisers run our code, a crash scores zero | half a day | Fresh clone + install + run passes on a second machine |
| 8 | **Exposure-aware variant** (only if §4 says the platform's sampler is part of the market) | Uses our biggest late Phase 1 finding | 1 day | Gate in the simulator vs agent v0 |

Suggested split for four people: rules + packaging (1, 7); agent v0 + round loop (2, 4); simulator + competitors (3, 6); explore/exploit (5). Item 8 goes to whoever finishes first.

## 3. Onsite checklist

- Laptops can run agent v0 and the round loop without the box or the 7 GB CSV (cache the `.npz` files and the item vectors on each laptop).
- A one-page runbook: commands for "new round data arrived", "rebuild agent", "sanity-check output".
- Decision rule for each round, written in advance: what we change if we lost share, what we keep if we won.
- Everyone has the repo cloned at the same commit and has run the smoke test.

## 4. Questions for the rules page or the organisers

1. What does an agent submit: code, a container, a ranked list per user, or a fixed slate?
2. Is it the same user/item world as Phase 1 (same ids, same generator)? Can Phase 1 data and item vectors be reused?
3. What is the score: clicks won, share of choices, revenue, or something else?
4. How many items does each agent show, and how are the agents' items combined in front of a user?
5. What data do we get between rounds: our own outcomes only, or everyone's?
6. Time and hardware limits for running and for updating between rounds. Internet and outside compute allowed?
7. Can we bring pretrained artifacts (item vectors, fitted constants), or must everything be built onsite?
8. Language and dependency constraints (Python version, allowed libraries, GPU or not).
