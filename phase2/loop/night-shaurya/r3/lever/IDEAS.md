# r3 LEVER FINDER: warm pick rule after the first 36 h (t >= T0 + 36 h), user half 0

Question: on warm rows after T0 + 36 h, where #152's rule is missdecay m 0.1 d 0.1, does any pick rule beat it?
Answer: **no.** All three hypotheses FAIL the probe bar (dLB >= +0.2 at >= 2 SE). Nothing goes to the queue.

Setup: `probe.py` (this folder), validated scorer `score_warm` (round-2 labels). T0 = min x_pred timestamp of round 2.
Rows = warm clicked rows with t >= T0 + 36 h and user half 0, where **half = int(md5(user_id).hexdigest(), 16) % 2**
(this loop had no shared hash before; confirmers should reuse this one). That leaves 9,537 rows. Half 1 was not looked at.
Reference = sw.missdecay (m 0.1, d 0.1) = #152 on these rows: LB 53.76, on-slate 99.85 %. SE = user bootstrap, B = 1000.
Outputs: `h1.out`, `h23.out`. Variants tried: 16 + 5 + 5 + 1 control = 27.

## H1: joint (m, d) grid after 36 h (new angle: d, the "since" decay, was never tuned; only m was, in Q6)
Mechanism: later in the round, the history's "displays since the last click" is older, so its weight might need to change.
Grid m in {0.05, 0.1, 0.15, 0.2} x d in {0, 0.05, 0.2, 0.4}.
- Best: m 0.1 d 0 at **+0.16 ± 0.36** (h2h +2.3 ± 7.1, on-slate 99.94 %); m 0.15 d 0 +0.12 ± 0.34; m 0.15 d 0.05 +0.01 ± 0.31.
- m 0.15 d 0.1 (Q6's +0.28 after 36 h) is not beaten. A larger d hurts (m 0.2 d 0.4: −1.73 ± 0.59). A smaller m hurts (m 0.05 d 0: −3.01 ± 0.66).
- The surface is flat at (0.1, 0.1) within 1 SE. **FAIL.**

## H2: Copeland / Condorcet among the top-K missdecay candidates, from co-display records
New angle vs the dead Fable per-user utility model: no parametric fit and no prior. Count, for each pair, how often the
user clicked i when j was also on the slate. A challenger replaces the leader only if it beats the leader by at least
`margin` co-display wins and is not beaten by any other top-K item. This targets the ">= 3 favourites on the slate" row.
- margin 1: −5.06 ± 0.68 (K2), −7.05 ± 0.75 (K3), with on-slate down to 92–95 %.
- margin 2 (K2/K3/K5 give identical picks, 2 % differ): **−0.07 ± 0.19**, h2h +2.8 ± 9.6 on 181 rows. **FAIL.**
- Reading: the pairwise record mostly picks the items that rivals also show (the slate leader); missdecay's counts already
  hold that information.

## H3: Beta-shrunk per-item CTR, (c + a·p0)/(s + a)/(1 + d·since), with p0 = the user's overall CTR
Mechanism: a pure conversion-rate ranking (empirical Bayes) instead of missdecay's count-minus-misses.
a in {2, 5, 10, 20}, d in {0, 0.1}: from **−7.7 ± 0.85 to −13.5 ± 1.0**, h2h −3.5 to −7.2 (± 2.9). On-slate drops to 84–90 %
because high-CTR, low-volume items are not on the realised slate. **FAIL** (and ratio rules were already near-dead in
luka's r2disc/ratio).

## Control
Random among missdecay's top 2: −13.6 ± 0.84, h2h −6.5 ± 2.2. The scorer separates rules well; the null results are real.

## Leak note
All rules use only pre-round history (h.stats / h.events) and the row timestamp. The time gate uses T0 = min x_pred
timestamp, which is known at x_pred time. The user half is a fixed hash of user_id. No label is used by any pick.

## Where it would go in `_r3_rules`
Nowhere. Keep the post-36 h branch at missdecay m 0.1 d 0.1. If the team wants a free bet: m 0.1 d 0 after 36 h is
+0.16 ± 0.36 (P(gain > 0) ≈ 0.67; worst case about −0.5). It is below the bar and not worth a code change before round 3.
Conclusion: after 36 h, missdecay is at a local optimum for pre-round-history rules. The remaining headroom (the >= 3
favourites row) needs in-round information, which other loops hold.
