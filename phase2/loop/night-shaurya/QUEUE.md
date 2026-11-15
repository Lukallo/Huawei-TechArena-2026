# QUEUE (night loop shaurya). Format: `## Q<n> [OPEN|RUNNING|PASS|FAIL|BLOCKED: reason] title`

Bars are the ones in BRIEF_COMMON.md. Every item: mechanism, evidence, pre-registered bar, where it goes in the code
(a `warm_rule` value in `_r3_rules`, default off), and a leak note.

## Q1 [OPEN] Quality × recency repeat consumption (Benson, Kumar & Tomkins, WWW 2016; Anderson et al., WWW 2014)
- **Mechanism:** P(re-pick i) ∝ q(i) · f(k_i).
  - q = item re-pickability: the Beta-smoothed share of wins when the item was a re-consumption candidate, estimated
    from other users.
  - f(k) = the empirical curve for the winner being the k-th most recent distinct past click.
  - The papers agent tested the recency power law WITHOUT item quality (rejected); this adds q and an estimated f.
- **Evidence:** none yet (pre-registered rule from `phase2/probes/2026-11-14_shaurya-ideas/PREREG2.md`, PR #146,
  not run).
- **Bar:** lever PASS. **Code:** `warm_rule: "repeatq"`.
- **Leak:** q and f are fitted on events strictly before the held-out time.

## Q2 [OPEN] First-order Markov next item (item-to-item transitions; the Markov half of FPMC, Rendle et al. WWW 2010)
- **Mechanism:** T[a][b] counts how often a user's next click after a was b. Candidates = the user's valid past
  clicks plus the valid successors of their last click; pick argmax P(b | last click). It can offer never-clicked
  items. research2's Markov chain models user state, not item transitions.
- **Bar:** lever PASS. Also report the share of non-past picks and their on-slate rate (an off-slate risk).
- **Code:** `warm_rule: "markov"`. **Leak:** transitions from clicks before the held-out time only.

## Q3 [OPEN] Borda rank aggregation (Dwork, Kumar, Naor & Sivakumar, WWW 2001)
- **Mechanism:** the rank sum over four rankings of the valid past clicks: clicks c, missdecay's score, recency, and
  item q (Q1). Unsupervised, with no hand-weighted formula.
- **Bar:** lever PASS. **Code:** `warm_rule: "borda"`. **Leak:** as Q1.

## Q4 [OPEN] Boredom / item lifetime (Benson et al. 2016: re-consumption ends when an item "dies" for the user; Kapoor et al. 2015, boredom)
- **Mechanism:** per item, a hazard of abandonment as a function of how many times the user has already consumed it.
  An item past its typical lifetime (count of clicks relative to its population re-click curve) is down-weighted.
  Explicitly NOT probed by the papers agent.
- **Bar:** lever PASS. **Code:** `warm_rule` variant, or a multiplier on missdecay.
- **Leak:** the lifetime curve is fitted before the held-out time.
