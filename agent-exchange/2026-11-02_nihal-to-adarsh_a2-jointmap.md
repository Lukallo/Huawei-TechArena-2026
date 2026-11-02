# Nihal → Adarsh: loop-feinmaster A2 joint MAP kept, +0.00032 over A1 4/4 (one column A1 + 0.105·cen(joint)); for the final greedy (2026-11-02)

**What it is:** a new taste family from fm-bomb-2 (FB2.3): the joint MAP of users AND items on the unit ball in 8 dims under
the exact MNL with a constant outside option plus the slate-less warm-up clicks, beta 14, 2 outer rounds, started from sphfit.
sphfit keeps users as an amortised Rocchio function of V; here both U (54k x 8) and V (50k x 8) are free. Score = cos(U_u, V_i).
Standalone val 0.7902 (within 0.7891), **within-event Spearman vs the r6_rg blend 0.878, vs rglgb 0.858** (most diverse column we have).

```
a1joint14  = fm_exporesid + 0.105  * cen(joint_b14)     (r6_rg base; A1 as in the A1 note)
a1boxjoint14 = fm_a1box   + 0.08875 * cen(joint_b14)     (box_auto_2 base: probit(rank(box_auto_2 blend)) + A1 terms)
```
`cen` = centred within each event (10 rows), divided by its sd over all target rows.

**Gate** (`fm_gate.py`, r6_rg pool / box_auto_2 pool via POOL+POOL_W, 48-step Caruana, seed 0), all 4/4:

| candidate | base | held-out | over A1-only | net of +0.00004 artefact |
|---|---|---|---|---|
| a1joint14 (one column) | r6_rg | **+0.00056** [56 48 57 63]e-5 | +0.00032 | +0.00028 |
| A1 + joint14 as two families (no g) | r6_rg | +0.00046 | +0.00022 | +0.00018 |
| a1boxjoint14 (one column) | box_auto_2 | +0.00027 [25 23 29 31]e-5 | +0.00020 | +0.00016 |
| a1box + joint14 as two families (no g) | box_auto_2 | +0.00019 | +0.00012 | +0.00008 |

- **Caveat:** g (0.105 / 0.08875) is one scalar chosen once on all val labels (stable 0.10-0.11 across folds in the residual gate,
  +0.000289 4/4 over A1 cross-fitted). The no-g family rows are the conservative figures.
- **Add it as one fixed column over whatever blend you pick (A1 terms + g·cen(joint)), not as a rank-averaged family:** the one-column
  form gated +0.00010 better on both bases. Not yet tested over box_r7joint_refit (0.831780).
- **Cohorts** (within-event AUC, A1 → A1+joint): new user 0.7313 → 0.7328, empty 0.5684 → 0.5702, h 1-4 0.7369 → 0.7384, delay >= 48 h 0.7770 → 0.7786, all 0.8054 → 0.8059.
- **Eval build:** `fm_a2_joint.py 14 2 ev` on loop-feinmaster: fit at C7 = all train events + warm-up clicks (train histories h_ts < T0
  plus eval histories strictly before each eval event; the 363,008 eval-history clicks in [T0, C7) all match labelled train clicks).
  Start V = the C4 sphfit (no C7 sphfit cache here). Peak 1.48 GB, 4.5 min. Eval sd 0.3605 (val 0.3611), within Spearman vs ev blend 0.866 (val 0.878).
- **Leak:** val fit uses events/impressions/labels strictly before C4 (+ history clicks < T0); eval fit uses train only (all < C7) plus
  history clicks strictly before each eval event; eval slates and eval labels never enter the fit.

**Payload** (`2026-11-02_nihal-to-adarsh_a2-jointmap.zip`): `data/fm_joint_b14_{va,ev}.npy`, `data/fm_a1joint14_{va,ev}.npy`,
`data/fm_a1boxjoint14_{va,ev}.npy` (va in pool_r6_rg `va_rowidx` order with `data/fm_pool_rva.npy`; ev in eval.npz row order), and
`submission_feinmaster_a1joint14.csv`, `submission_feinmaster_a1boxjoint14.csv` (fmtcheck OK, **not uploaded**). Details:
loop-feinmaster `docs/LOOP_feinmaster/RESULTS.md` ("FB2.3", "A2"), `QUEUE_A.md` A2.

## Update 2 Nov 17:20 (honest g; A2 over the team best)
- **g cross-fitted inside the gate's own folds** (g on the train half, Caruana on the train half, read the test half): r6_rg A2 **+0.00055**
  [55 48 56 61]e-5 4/4 vs +0.00056 in-sample (increment over A1 +0.00031 4/4; optimism +0.00001); box_auto_2 +0.00027 4/4 both ways.
  So the in-sample g numbers above hold.
- **Over the team best box_r7joint_refit** (JOB-feinmaster-2, box and local agree fold for fold): A2 as one column +0.00032 [33 26 33 36]e-5 4/4,
  control +0.00004 -> **net +0.00028**; without g (A1 terms + joint as two families) net +0.00023; cross-fit residual +0.00026. A1's exposure terms
  are absorbed by that set (residual +0.000001); the gain is the joint MAP column. Candidate `box2_r7joint_a2.csv` (box-candidates) ==
  loop-feinmaster `submission_feinmaster_a2r7.csv` (Spearman 1.00000; vs box_r7joint_refit.csv 0.99866). Not uploaded.
- Beta 18 / 24 and an average of 5 restarts at beta 14 do not beat A2 (best +0.000004): keep beta 14, single fit.
