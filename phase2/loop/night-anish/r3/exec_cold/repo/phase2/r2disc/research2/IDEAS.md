# Dynamic user state + competitive slates: literature and ideas for rounds 3-4 (research2, 14 Nov ~17:25 Dublin)

Folder: C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/research2/
Scripts: `probe.py` (counter-vs-clock tables), `emu.py` (state-table and forward-propagated rules vs shipped),
`emu2.py` (hit gate by state value), `gap.py` (ratio-aware value of adding a hit, by gap and click count),
`chain.py` (commit-vs-rotate curve), `age.py` (catalogue metadata as hit finder).
Emulation = same as the brief (history = pre-round + round-1 events before day T, state frozen at T, test = clicked
round-1 rows >= T of users with a valid past click). It reproduces the shipped rule exactly: 6,065 rows, on-slate
93.1 %, on-slate score 57.7, LB 53.69 at T=4. Round-2 labels were not available; every number is round 1.

## Verdict
- No dynamic-state rule beats the shipped pick for warm users. A state table and a forward-propagated state model
  both lose 2.6-4.2 points on the lower bound, and their exact head-to-head is inconsistent (+0.4 to +23).
- The one place the dynamics pay is rows where WE add an item (new users, users whose best item has one click).
  There the literature and our data agree on a concrete schedule (idea 1), worth about +0.5 to +1.5.
- Three hypotheses I tested and rejected are listed at the end so nobody redoes them.

## New measurements (round-1 pooled data)
1. **The decay is driven by the exposure counter, not by the clock** (`probe.py`). Win share on clicked slates,
   item clicked >= 4 times, by exposures since its last click (rows) and hours since that click (columns
   <3 / 3-12 / 12-24 / 24-48 h): 0 exposures 71 / 68 / 70 / 71; 1: 66 / 61 / 61 / 63; 2: 56 / 56 / 55 / 55;
   3-5: - / 45 / 49 / 48. Same flat rows at 2 and 3 clicks. The "58 % within 3 h vs 45 % after a day" figure is
   mostly a mix effect of click count and counter. Only exception: items with ONE click, under 3 h: 45.7 % vs
   31-34 % later (n = 619).
   Never-clicked items do not recover with rest after 1 exposure (9.9 / 10.7 / 9.9 / 9.4 / 9.0 % at <3 h .. 48-96 h)
   and recover slightly after 3-5 exposures (4.4 % under 3 h, 7.9 % at 24-48 h).
2. **The frozen counter still predicts the shipped pick's success through the window** (`emu.py`). On-slate win
   rate of the shipped pick by its exposures-since-last-click at T (0 / 1 / 2 / 3-5 / 6-8 / 9+), user's first two
   rows: 64 / 59 / 54 / 50 / 48 / 41 % (T=4), 65 / 56 / 51 / 47 / 39 / 41 % (T=3); rows 5-8 at T=2: 59 / 54 / 48 / 43 / 44 %.
   It is a confidence signal, but using it to switch items does not pay (below).
3. **A hit's first-exposure click rate is the same for every kind of user: 14-15 % per row** (`gap.py`; hit =
   best first-exposure item known before T, user never shown it). By top click count 1 / 2 / 3-4 / 5+: 14.4 / 14.6 /
   15.9 / 12.1 % (T=2). It raises the slate's click rate by 3-18 points.
4. **Committing to one added item does not decay to zero** (`chain.py`, Markov chain on (clicks, exposures) with
   measured transition rates). Expected win share of our 1st..6th consecutive offer of an average never-shown item:
   new users 33 / 28 / 25 / 22 / 23 / 21 %, then flat at 21-22 % (37 % of users have clicked it by row 15);
   users with history 10.8 / 9.7 / 8.9 / 8.3 / 7.9 / 7.2 %, then 7.5-8.7 %. The plateau is about 0.65 x the first value.
5. **Exploration so far is thin.** Only 63 of ~8,000 catalogue items were ever shown for the first time to a user
   with history in round 1; 33 have >= 30 clicked first exposures. First-exposure win share is a stable item
   property (split-half correlation 0.78 over 32 items) and unrelated to pre-round win share (0.08 over 33 items).
   Catalogue metadata (validity length, time left) shows no usable relation (`age.py`).

## The three questions
**(a) Known schedule of 15 rows.** For a warm favourite the schedule changes nothing: rivals put it on the slate
anyway (93 %), our duplicate adds no exposure, and its expected value is level over the window. For an item only we
add, each of our offers moves its counter, so it is a "rotting" arm that can turn into a habit. Because recovery
comes from a click and not from rest (measurement 1), spacing by timestamp is worthless; only the ORDER and COUNT of
our offers matter. Greedy by current expected value is the right policy: offer the item whose next-exposure value
is highest, where the j-th exposure of an item is worth (first-exposure value) x r_j, r = 1, 0.84, 0.76, 0.65, then
flat at 0.65 (measurement 4). So: use each hit about 3 times in descending first-exposure value, then commit to the
best one. Never go back to shown-never-clicked items with 3+ exposures (4-6 %).
**(b) Time of row.** No for the choice among past clicks: at a fixed counter the clock is flat. The timestamp tells
three other things: how many unseen rows separate the row from the frozen state (row index), validity, and the
row's weight (slate click rate falls with days since the last click). I tested whether dormant users are the place
to add a hit; they are not (rejected idea C). Single exception to probe on round-2 labels: a row under 3 h after
the user's last observed click on a one-click item (rounds are contiguous, so this exists only on first rows).
**(c) Why never-shown hits work.** Two mechanisms, both standard in simulators of this family (logit choice with a
no-click option, item quality term, per-item exposure penalty). First, the items every team offers have burnt their
counter while a hit is at exposure zero. Second, the score is a ratio: clicks a fresh item draws from "no click"
create new clicked slates that are 100 % ours. Break-even: offer the hit iff h x (1 - S x (1 - c)) > c x W_F, with
h = hit click rate per row (0.145), S = our score level (0.55), c = the user's slate click rate, W_F = favourite's
win share. That gives "favourite wins fewer than ~8 % of rows", which is met at one click (3-7 %), borderline at two
(9-15 %), not at 3+ (18-49 %). Measured the same way (`gap.py`, value per 100 rows = wins - S x clicked slates, hit
row vs control row): one click +1.7 (SE 1.2) / +5.1 (2.0) / +5.5 (2.9) at T=2/3/4; two clicks -4.5 / -2.0 / +2.0;
3-4 clicks -18 / -8 / -5; 5+ clicks -39 / -40 / -31. Control rows are not randomised (whoever added the hit chose them).
Finding the next ones: only first-exposure outcomes identify them. Rank every item by shrunk first-exposure click
rate from the pooled labels; round-2 labels add whatever the exploring team showed. Do not pay for exploration
ourselves: labels are pooled, so every team learns what we learn and our rank does not move (idea 3).

## Ideas for rounds 3-4, ranked by expected gain

### 1. Hit rotation schedule on rows where we add the item (+0.5 to +1.5; untested beyond first exposure)
Rule. Segment = users with no valid past click, or whose most-clicked valid item has exactly 1 click.
Hit list H = items valid at the row time, ranked by q_i = (clicked first exposures + 3) / (first exposures on
clicked slates + 20), requiring >= 30, computed from all pooled labels, keeping q_i >= 0.20.
For each user walk the rows in time order with counter m_i = times the user has seen item i (history + our own
earlier offers this round); offer argmax over H and the baseline pick of value: q_i x r(m_i) for hits, with
r = 1, 0.84, 0.76, 0.65, 0.65..; baseline value = 0.22 for the one-click favourite, 0.40 for the consensus item on
a new user's rows 1-3 then 0.22. One-click users: cap at 2 exposures per hit (measured only that far).
Offline test on round-2 labels (pass bars): (i) the round-1 hits keep a first-exposure win share >= 1.3 x the
segment baseline on the same rows, n >= 100 clicked rows, both user halves; (ii) the 2nd and 3rd exposure of a hit
keep >= 0.75 x its first-exposure value (round 1 has n = 349 second shows of one hit: 22 % vs 25 %); (iii) the
per-row value (wins - S x clicked) of hit rows beats control rows for one-click users by >= 2 SE pooled.
Sizing: 4 hit rows on 17.8 % of rows at +4 per 100 rows is about +0.5; every further verified hit adds about +0.25,
plus the new-user rows. Predict time: per-user shown counts, catalogue validity, row order; O(rows x |H|), under 1 s.

### 2. Free-ride on exploration; exploit only in the last round (0 cost, avoids about -0.2 per exploring round)
Rule: never offer an unmeasured item. Rebuild H from each new label file (first exposures made by any team).
Reason: information is public after each round, so exploring buys no relative advantage and costs our own rows;
shared credit means copying a hit is free. Test on round-2 labels: count items with >= 30 new clicked first
exposures and how many pass q >= 0.20 (round 1: 2 of 33). If nobody explored in round 2, H stays at 2 items and
idea 1 is capped near +0.5.

### 3. Counter-aware model only for the first rows of the round (0 to +1; currently fails the gate)
Rule: value of each valid past click = table W[click bucket, exposures since last click] pushed forward k rows
with the Markov chain (shown with the item's slate frequency f, click with rate Q[state]); pick argmax, or keep
the shipped pick unless the gain exceeds 0.05. Round-1 result vs shipped (T=4 / 3 / 2): frozen table dLB -4.2 / -3.0 /
-4.2 (SE 0.3-0.4), head-to-head +0.4 (5.3) / +18.8 (5.1) / +8.7 (4.7); forward-propagated dLB -4.1 / -2.6 / -3.1,
head-to-head +3.3 (5.7) / +22.9 (5.4) / +2.8 (4.4); with the 0.05 margin dLB -2.8 / -1.4 / -2.1. Propagating
forward is better than freezing (rows 5-8 at T=2: -2.8 vs -4.4) but both lose LB because they pick items rivals
offer less often, the same trade mode 4 makes. Retest on round-2 labels with the exact round-start state; pass bar:
head-to-head > 2 SE on BOTH halves and at k <= 2 and k > 2. Otherwise drop it; mode 4 already carries these features.

### 4. Last-click override inside 3 hours for one-click items (at most +0.1)
Rule: if the row is under 3 h after the user's last observed click and that item has 1 click, offer it.
Evidence 45.7 % vs 31-34 % (n = 619, online state). Applies only to a user's first row(s) of a round.
Test on round-2 labels: first rows within 3 h of the last round-1 click, exact head-to-head vs shipped, pass at +2 SE.

## Tested here and rejected
- A. State table or forward model as the warm pick: see idea 3 numbers.
- B. Gating the hit by the favourite's state value W instead of click count (`emu2.py`): hit minus shipped on rows
  with the hit on the slate, W <= 0.35: about +5 (n = 487), +6 (n = 122), +20 (n = 88) at T=2/3/4, against +18 / +38 /
  +27 for the plain "one click" gate. The click-count gate is better.
- C. Targeting dormant users by time gap (`gap.py`): value difference by days since last click <1 / 1-2 / 2-4 / 4+:
  -14.5 / -8.1 / +1.8 / -3.7 (T=2), -13.7 / -6.0 / -2.6 / +3.3 (T=3), -14.3 / -1.8 / -2.3 / -0.8 (T=4). Within one-click
  users the gap adds nothing (+4.8 / +2.7 / +1.9 / -0.1, pooled). Click count is the gate, not the gap.
- D. Catalogue metadata as a hit finder (`age.py`): nothing usable.

## Sources (titles, authors and links confirmed by web search today; model details partly from memory)
1. RecSim: A Configurable Simulation Platform for Recommender Systems. Ie, Hsu, Mladenov, Jain, Narvekar, Wang,
   Wu, Boutilier. 2019. https://arxiv.org/abs/1909.04847 - latent user state changed by each consumed item; slate
   choice by a logit model with a no-click option (choice-model detail from memory).
2. KuaiSim: A Comprehensive Simulator for Recommender Systems. Zhao, Liu, Cai, Zhao, Liu, Zheng, Jiang, Gai.
   NeurIPS 2023. https://arxiv.org/abs/2309.12645 - list-wise request, whole-session and cross-session retention
   levels; the return-time/retention layer is the analogue of our "click rate falls with time since last click".
3. Virtual-Taobao. Shi, Yu, Da, Chen, Zeng. AAAI 2019. https://arxiv.org/abs/1805.10000 - simulator learned from
   logs; warns that policies over-fit simulator quirks (their action-norm constraint), i.e. stay near logged behaviour.
4. Rebounding Bandits for Modeling Satiation Effects. Leqi, Kilinc-Karzan, Lipton, Montgomery. NeurIPS 2021.
   https://arxiv.org/abs/2011.06741 - reward falls with consecutive exposures and rebounds with rest; with identical
   dynamics a cyclic greedy schedule is optimal. Our data has no rebound with rest, so cycling has no value here.
5. Rotting Bandits. Levine, Crammer, Mannor. NeurIPS 2017. https://arxiv.org/abs/1702.07274 - reward decays with
   the number of pulls; basis for "offer by next-exposure value" in idea 1.
6. Recharging Bandits. Immorlica, Kleinberg. FOCS 2018. https://researchr.org/publication/KleinbergI18 - payoff is
   an increasing concave function of time since last play; planning over a known horizon. Contrast case for (a).
7. Fighting Boredom in Recommender Systems with Linear Reinforcement Learning. Warlop, Lazaric, Mary. NeurIPS 2018.
   https://proceedings.neurips.cc/paper_files/paper/2018/file/210f760a89db30aa72ca258a3483cc7f-Paper.pdf - reward
   linear in the recent action history; a planning policy beats fixed and greedy ones.
8. Just in Time Recommendations: Modeling the Dynamics of Boredom in Activity Streams. Kapoor, Subbian, Srivastava,
   Schrater. WSDM 2015. https://experts.umn.edu/en/publications/just-in-time-recommendations-modeling-the-dynamics-of-boredom-in-/
   - hidden semi-Markov model with sensitisation and boredom states over gaps between consumptions.
9. Modeling User Consumption Sequences. Benson, Kumar, Tomkins. WWW 2016.
   https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf - boredom shows as growing gaps before an item is
   abandoned. With The Dynamics of Repeat Consumption (Anderson, Kumar, Tomkins, Vassilvitskii, WWW 2014; recency
   and quality dominate, no satiation in their data) and Predicting Music Relistening Behavior Using the ACT-R
   Framework (Reiter-Haas et al., RecSys 2021, https://arxiv.org/abs/2108.02138): the earlier papers agent already
   showed these decays add at most +0.1 to +0.7 here.
10. Competing Bandits: The Perils of Exploration Under Competition. Aridor, Mansour, Slivkins, Wu.
    https://arxiv.org/abs/2007.10144 - competition pushes firms to greedy play; basis for idea 2.
    A Game-Theoretic Approach to Recommendation Systems with Strategic Content Providers. Ben-Porat, Tennenholtz.
    NeurIPS 2018. https://proceedings.neurips.cc/paper/2018/hash/a9a1d5317a33ae8cef33961c34144f84-Abstract.html and
    Best Response Regression (same authors, NIPS 2017): optimise against the rivals' predictors rather than for
    accuracy, which is what mode 4 already does.
