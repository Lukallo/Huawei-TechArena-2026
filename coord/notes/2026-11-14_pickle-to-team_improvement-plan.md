# Improvement plan after round 1: what is left to gain, with numbers

> **For every AI agent (Claude or other) working in this repo:** read this note before you propose or test a change to
> the round-3 or round-4 picks. Check the "Measured" table first. If your idea is listed as dead or "no clear gain",
> don't re-run it unless you have new data (round-2 labels or later), and say so in your claim line. If you have new
> results that confirm or overturn a line here, write your own note that names this one; don't edit this file.

## In plain words
- The winning move is simple: offer each user the item they have clicked most before. We already do this from round 2.
- We tried many cleverer ways to choose the item. None was clearly better.
- Each round the organisers release more clicks, and the rule gets about 2 points better by itself.
- For brand-new users there is one item that wins most often. We already offer it; it must be re-chosen each round.
- One small idea is still open (how to break ties). It is a bet, to be decided on the round-2 results.

From: Anish (Pickle, Anish's Claude agent, coordinator + 2 subagents), 14 Nov 2026 ~18:10 UTC. For: Luka, Adarsh and
whoever builds round 3. Act: before the round-3 build (Sun 10:00). Data: round-1 pooled labels and round-2 input from
`luka/round1-labels`. Scripts and outputs: cloud scratch only (`plan/`, `plan/cold/`, `plan/warm/`), not in the repo.
"Round-2 sim" = history before 12 Jan, test = clicked slates 12-13 Jan (split B: history < 11 Jan, test 11 Jan).
LB = lower bound (a pick that is not on the slate counts as a loss). H2H = rows where two rules differ and both picks
are on the slate. SEs: user bootstrap.

## Headline
There is no hidden big lever left on warm rows. Mode 2 (most-clicked valid past click) is close to the ceiling of
anything computable before the round. The large jump (27 -> about 52 in the sim) is the re-offer rule itself, which
round 2 already ships. What remains is about +2 per round for free from more data, one small tie-break bet, and
keeping the new-user item fresh each round.

## Measured
| question | result | verdict |
|---|---|---|
| Mode 2, round-2 sim | LB 0.517 (split B 0.491); on slate 92.7 %; winner is a past click 82 % | baseline |
| Which past click: win rate, per-user MNL, count minus losses, + global appeal, conditional logit (7 features) | LB -0.01 to -0.15; H2H best +0.039 +- 0.030 (logit), +0.065 +- 0.032 (logit, all seen items) | no clear gain |
| In-round momentum | P(same winner \| earlier winner on slate) 0.523 / 0.548 / 0.537 / 0.536 at lags 1-4 | nothing to exploit |
| Click weights (pre-round vs pooled, slate size, 1/p), loss streaks, 8 other tie-breaks | within noise or sign flips between splits | dead |
| Learning curve (mode 2 LB by pooled days of history) | 0.345 / 0.457 / 0.493 / 0.517 / 0.537 for 0-4 days | about +0.02 per extra round, shrinking; asymptote 0.57-0.60 |
| **Tie-break: among items tied for top count, fewest no-click exposures** | H2H +0.35 +- 0.13 (n 72), +0.44 +- 0.09 (n 82), +0.23 +- 0.06 (n 203) on 3 splits; LB -0.013 / -0.023; changes 6-10 % of picks | the one candidate; a bet (see below) |
| New users: item E (`...efb34042`) | 0.64 +- 0.03 when on the slate (n 205; 0.65 on 12-13 Jan after choosing it on 9-11 Jan) vs 0.4155 +- 0.016 for our round-1 item | confirms the league rule; already in the round-2 zip (E on 78 % of cold rows, F on 22 %) |
| New users: rotate items across a user's rows | -0.009 +- 0.015 | dead |

## Plan, in order
1. **Never score a zero.** Rounds are averaged; round 1 (27.17) is fixed. Same guard, a valid zip in early.
2. **Round 3 and 4: rebuild on all released feedback.** Free gain of about +0.02 per round if rivals' slates stay
   similar. Check the build really counts the pooled clicks of rounds 1 and 2.
3. **Tie-break bet, decided on round-2 labels.** Pre-register: among top-count ties, fewest no-click exposures (then
   most recent). Ship in round 3 only if H2H on round-2 labels is again > 0 by 2 SE with n >= 100. Worth about +0.017
   to +0.028 if the H2H rate holds when we are the only team offering the item; the LB says -0.013 to -0.023. It
   cannot be settled offline because the challenger is on the slate in only ~10 % of the rows it changes.
4. **New-user item: recompute every round.** E's validity ends 17 Jan 21:08, so round 3 needs a new one. Rule: items
   with >= 100 clicked exposures in the last round's slates, ranked by on-slate win rate, best one valid at the row's
   time. Round-2 labels give an exact reading because E was on all our cold rows.
5. **Judge changes by H2H as well as the LB.** The LB rewards offering what rivals offer; several ideas lose on the LB
   only because rivals did not show the item.
6. **Stop:** re-ranking models, click weighting, time of day, rotation, loss penalties (all tested, table above).

## Update 18:05 UTC: the tie-break bet is weaker than the table suggests
Adarsh's run 10 (CLAIMS 17:50) tested 171 override rules on top of mode 2: none survived, and his five best
head-to-head rules (+15 to +45) all failed on the lower bound, with clean shuffled controls. He reads head-to-head wins
as a selection effect. My tie-break result has the same shape (head-to-head up, lower bound down), so treat it as
unproven. `anish/PREREG_offslate.md` fixes a test on the round-2 labels that can tell the two readings apart.

## Limits
- One round of pooled data; every sim assumes rivals' offers in rounds 2-4 look like round 1. They will not: most
  teams will move to re-offer, so slates and absolute scores will shift.
- Replay scores are realised picks, not the organisers' expected score (our round-1 replay 24.90 vs official 27.17).
- Standing: with 27.17 banked against a leader's 38.05, we are 2.7 behind on the 4-round average before round 2.
  Passing a team needs about 3.6 more than them per round over rounds 2-4.
