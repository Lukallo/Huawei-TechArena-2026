# Results

> **CANDIDATE BOMB (30 Oct): bilinear exposure term.** tsf20 + bilinear exposure scores **0.81407 vs 0.81308**
> (+0.00156 [+0.00131, +0.00189] vs its own residual baseline). Source: round-5b executor, `logs_r5b/bilin_stack.log`.
> The real sampler has about 10 user-specific exposure dims, independent of taste and hinge-shaped in logit; they
> act on within-slate shares, not on has-click (discoverer round 2). Next: Q11 puts a share-only exposure term into
> every production family (GBDT cache, MNL candidate logits, posterior), with full VAL_DAY=4 + final eval files, then
> the team greedy.

One entry per tested idea, newest last: queue id, script, standalone AUC, stack or global AUC vs the current best
validation, CI, verdict. Reference: the best single model is about 0.8131 on VAL_DAY=4 and the team blend 0.8141.

## Q0 (30 Oct): ACTOR-ALCHEMIST (AA) V31, reverse-engineered and blended. DONE, fallback path (step 3)

Scripts: `r5l_aa_seg.py` (eval segments), `r5l_aa_valcoh.py` (validation cohorts), `r5l_aa_theory.py` (blend-gain
model), `r5l_aa_blend.py` (files). Outputs are in `data/aa/`: `seg.txt`, `seg_extra.txt`, `valcoh.txt`, `theory.txt`,
`theory_w60.txt`, plus `aa_ev.npy`, `v30_ev.npy` and `head_ev.npy` (eval-row order) and `team_va.npy` / `team_ev.npy`.
Their repo is cloned at `data/aa/repo` (commit d090c4f, 30 Oct). Run it with `core.longpaths=true` on Windows.

**Step 2 (validation predictions for AA) isn't feasible.** V31 is `sigmoid(0.95·logit(V30) + 0.05·logit(MLP))`.
V30 is frozen in `ensemble.npz` as eval probabilities only. Rebuilding it needs the whole V1 to V30 chain, and their
own TRAINING.md says the package can't run on other inputs. The binaries (validation NPZs, features, weights for
other snapshots) weren't uploaded. Only the 5% MLP head could run, and only on the Jan27 snapshot representations,
which were fitted on clicks from Jan24 to 26, i.e. our validation labels. So it would leak. Q3 (rebuilding their
families) stays the honest route.

**Their local validation is our split.** AA's "Jan24" is the first event per user in [Jan24, Jan27): 47,928
events, the same count as our VAL_DAY=4 rows (`ovn_Rva`, 479,280 rows). Their new-user cohort has 2,860 events
and so does our `u_imp = 0`. Their "Jan26" is our day-6 split (35,138 events in both). So their audit numbers compare
directly with ours:

| VAL_DAY=4 cohort (their audit_24.json) | events | AA V31 | our tsf20 LGB | our team | team − AA |
|---|---|---|---|---|---|
| all | 47,909 | 0.8089 | 0.8130 | 0.8142 | +0.0053 |
| known user | 45,049 | 0.8127 | 0.8167 | 0.8178 | +0.0051 |
| new user | 2,860 | 0.7377 | 0.7465 | 0.7469 | +0.0092 |
| empty history | 552 | 0.5324 | 0.5650 | 0.5628 | +0.0305 |
| history 1–4 | 5,894 | 0.7407 | 0.7425 | 0.7449 | +0.0042 |
| history 5–19 | 23,694 | 0.8036 | 0.8079 | 0.8088 | +0.0053 |
| history 20 | 17,769 | 0.8356 | 0.8398 | 0.8410 | +0.0054 |
| delay 0–24 h | 35,022 | 0.8153 | 0.8196 | 0.8208 | +0.0055 |
| delay 24–48 h | 8,914 | 0.7926 | 0.7974 | 0.7986 | +0.0059 |
| delay 48 h+ | 3,973 | 0.7861 | 0.7868 | 0.7877 | **+0.0016** |

On the same recipe as ours (`pt2w`): day 4, ours 0.81068 vs AA 0.80890 (−0.0018); day 6, `pt2d6w` 0.83262 vs AA
0.83200 (−0.0006). Two caveats on Jan26: they early-stopped and selected all 31 versions on it, so 0.8320 is
optimistic, and Jan24 is their only untouched holdout. **Best estimate of AA's board score: about 0.8226 to 0.8250**
(Jan24 + our stable +0.0137 offset, or `pt2w`'s board-equivalent ≈ 0.8244 with the gap closing as data grows).
That is 0.003 to 0.005 below ours. Their README says "official score unknown", so there is no board anchor.

**Where they disagree on eval (`r5l_aa_seg.py`).**
- Spearman with our board file is 0.9661 (V30 alone 0.9661, the V31 head 0.9629, AA vs V30 0.99999).
- 89% of the rank-difference variance is *within* events. Within-event Spearman is 0.930 on average, and top-1
  agreement is 81%.
- Within-event agreement falls as the user's clicks get older. By hours since the last click it is 0.942 (< 6 h)
  and 0.892 (≥ 168 h). By delay since the cutoff it is 0.936 (0–12 h) and 0.905 (≥ 96 h).
- On repeat rows, AA ranks fresh repeats higher than we do: +0.011 for repeats < 24 h old, −0.0085 for ≥ 168 h
  (within-event rank-diff correlation with `in_hist_age_h` is −0.17).
- Between events (11% of the variance), AA ranks long-delay events lower (−0.016 at ≥ 96 h, ρ −0.12 with delay).
  It ranks h_len 1–4 users lower (−0.012) and new users higher (+0.011).
- AA is 0.968 with our models on popular items (pop q5) and 0.959 on unpopular ones (q1). Empty-history events
  agree least (ρ 0.80). AA's mean p is 0.0586 and our MNL's 0.0634. The event P(any) Spearman with our MNL is 0.949.
- **Reading:** AA's whole feature set uses an event-relative clock (exponential decays in hours on repeats,
  co-clicks and every history-similarity profile). Ours mostly uses position (last k) plus a few age features. AA's
  only near-parity validation cohort is delay ≥ 48 h, where the clock matters most. → Q8.

**Blend-gain model (`r5l_aa_theory.py`).**
- The model is binormal on probit-ranks with within-class correlation r. It was calibrated on 14 of our own
  validation pairs, comparing the actual rank-blend AUC over w against the model's bonus over linear interpolation.
  The ratio was 0.95 (per pair 0.82–0.99), so the model is accurate here.
  - Example: tsf20 + L_mnlsf_k24 (ρ 0.984) gave +0.00082 actual vs +0.00088 predicted.
  - Example: tsf20 + warm_k12 (ρ 0.969, −0.005) gave +0.00019 vs +0.00021.
- The eval Spearman with AA (0.966) maps to within-class r ≈ 0.965.

| AA board (assumed) | w = 0.15 | w = 0.30 | w = 0.50 | w = 0.60 | best w → AUC |
|---|---|---|---|---|---|
| 0.8226 (Jan24 + offset) | 0.82790 | 0.82781 | 0.82713 | 0.82654 | 0.19 → 0.82791 |
| 0.8245 (best estimate) | 0.82818 | 0.82837 | 0.82807 | 0.82768 | 0.31 → 0.82837 |
| 0.8276 (parity) | 0.82864 | 0.82930 | 0.82962 | 0.82953 | 0.50 → 0.82962 |
| 0.8290 | 0.82885 | 0.82972 | 0.83032 | 0.83037 | 0.58 → 0.83038 |
| 0.8310 | 0.82916 | 0.83033 | 0.83132 | 0.83158 | 0.71 → 0.83167 |

0.8305 needs AA's board score ≥ 0.8295 (+0.002 over ours), which contradicts their own untouched holdout. **Verdict:
the AA blend is worth about +0.0004 to +0.0007 on the board (w 0.15–0.30). It won't reach top 15 on its own.**

**Files** (rank blend `(1−w)·rank(ours) + w·rank(AA)`, re-ranked to (0, 1); row order and rowids identical to the
accepted `submission_team_greedy_tsn.csv`; 529,390 rows; no NaN; all strictly inside (0, 1)):

| file | Spearman vs AA | vs ours | expected board (AA at 0.8245 / parity) |
|---|---|---|---|
| `submission_r5_aa_w15.csv` | 0.97537 | 0.99924 | 0.8282 / 0.8286 |
| `submission_r5_aa_w30.csv` | 0.98326 | 0.99695 | 0.8284 / 0.8293 |
| `submission_r5_aa_w50.csv` | 0.99147 | 0.99148 | 0.8281 / 0.8296 |
| `submission_r5_aa_w60.csv` | 0.99456 | 0.98770 | 0.8277 / 0.8295 |

w = 0.65 was built and deleted: its Spearman with AA was 0.9958, above the 0.995 cap, so 0.60 is the top weight.
**Probe `w30` first.** It is the best or near-best file for any AA score in 0.8235–0.8276. Its board score also tells
us AA's level through the table: ≈ 0.8281 means AA ≈ 0.8235, ≈ 0.8293 means parity. Only if w30 scores ≥ 0.8292 is
`w50` worth a probe.
