# PREREG: data-only alt_hits rule vs #152's derivation, round-2 replay
Written 2026-11-15 08:33 UTC (date -u), before any round-2 label is read. Lists below were computed from /home/user/ta/data/r2in only.

## Mechanism (read from 9f94d04 solution.py)
alt_hits acts only on rows with no valid past click whose pick is a listed item the user was already shown; the pick
becomes the FIRST listed item the user was never shown and that is valid at the row time. On r2in, C152b's picks on
those rows are only ec17 (2,404) and 80aa (966), so with 2 items the list order cannot matter (q6b confirmed byte-equal),
and ~3,700 rows sit "stuck" on a shown hit (users shown both). The only lever a list has is (1) its first 2 items
(triggers) and (2) extra tail items = replacements for users who already saw both hits.

## Rule (derive_hits_r4.py, round input dir only; no model run)
Item stats over all feedback in the input: fe_shows / fe_win at a user's first exposure; last day = 24 h before the last
event; ld_shows / pd_shows = last / previous day shows; ld_fe / ld_fe_win = first exposures on the last day.
live = valid at the first x_pred time and ld_fe >= 100. HEAD = top 2 live items with fe_shows >= 200 by fe_win (OK if both >= 0.10).
- base = HEAD = [ec17, 80aa]  (expected = #152's list; then (b)=(a) for the head and the rule reproduces #152 model-free)
- v1 (first-exposure win rate): HEAD + up to 3 live, fe_shows >= 200, fe_win >= 0.05, by fe_win -> + fd22a, 5898, 7403
- v2 (rising last-day shows): HEAD + up to 3 live with ld_shows >= pd_shows, ld_fe_win >= 0.03, by ld_fe_win -> + fd22a, c3cc, 49df
- v3 (rival blanket offers): HEAD + up to 3 live, fe_shows >= 200, fe_win >= 0.04, by ld_shows -> + c3cc, 0ecd, c87a
- ctrlK: HEAD + per tail item of vK a random live item (seed 0) with total shows within +-25 % (else nearest), not in any
  list -> ctrl1 + 8266, 4e0c, c8e1; ctrl2 + 8266, c8e1, 53cd; ctrl3 + c8e1, 5f38, 82f7. Exact lists: work/list_*.json.
Three variants, fixed now. No further variants.

## Test
#152's own build (q6b build/orig.zip = unpatched 9f94d04 built on r2in, md5 1531cc52..., copied read-only), config
C152 = {"reoffer_recent":2,"tie_decay":0,"warm_rule":"missdecay","new_user_item":"prev_round","warm_early_h":36,"alt_hits":L}.
(a) L = #152 list (alt_hits_cmd derivation on C152b output = [ec17, 80aa]); gate: offers byte-equal to q6b orig_c152.csv.
(b) L = base, v1, v2, v3; controls ctrl1-3. Every file: 75,000 rows / 0 dup / 0 invalid.
Scoring: phase2/r3prep/score_round.py (9f94d04 copy) on r2lab labels, paired vs (a), user bootstrap 400 seed 0; plus
z, P(gain>0) (normal), worst = gain - 2 SE, md5 halves, and the touched-row count / win-loss on changed clicked rows.

## Bar
Lever PASS (per variant): dLB >= +0.30 at >= 2 SE vs (a), both md5 halves +, AND its matched control within 1 SE of 0.
3 variants tried -> I report the best with that count. Else BET: gain, SE, P(gain>0), worst. Negative at >= 2 SE = DEAD.
Prior: small. Stuck rows are users shown both hits; tail items' first-exposure rates (4-7 %) are near a stale hit's
3rd+-exposure share, so I expect |dLB| < 0.2. Single split (round-2 labels); round 1 has no alt_hits analogue built.
## Deliverable either way: derive_hits_r4.py + README.md (variant to ship = base unless a variant passes).
