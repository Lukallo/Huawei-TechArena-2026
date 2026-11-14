# PREREG (written 2026-11-14 before the confirm run; calibration runs calib.py lag 0/1 at T=3/4 were done first)

Estimator (primary, "CFV"): per warm clicked test row (round-1 rows >= T, history < T, as emu_r3.py), value of pick i =
1[click == i] if i is on the real pooled slate S; else e_i / (e_i + sum_S e_j), e = exp(utility) of a conditional logit
(bestresp's 20 features) fitted on round-1 pooled clicked events < T with features as of each event's day start (lag 0).
Lag 0 chosen on calibration (held-out gap -0.0 / -0.8 vs lag 1 -1.2 / -1.3); lag 1 reported as a sensitivity only.
Known approximation: CF slate = S + i (our r1 offer is kept on S, as the brief defines).

Comparisons (paired, same warm rows, user-bootstrap SE, 300 draws, seed 0), each on T=3 and T=4:
 (1) r3 = bestresp rival, thr 0.7, tie_decay 0.95, tie_consensus 0, own_prev  vs  anchor (shipped)
 (2) r3 + tie_consensus 0.7  vs  r3
 (3) trap: on r3, rows with 0 < f_pool(r3) <= 0.5 and a valid past click alt != r3 with f_pool > 0.7 (max nclk, f, dsum),
     switch to alt when nclk(r3) - nclk(alt) <= 1   vs  r3.  Extra control: same gate, random other valid past click.
Yardsticks: LB, h2h (both on slate & differ: mean diff, n), CFV.

Verdicts (fixed now):
 - Sanity: (3) CFV must be negative at >= 3 SE on both splits; otherwise the estimator is declared wrong and no verdict given.
 - "real gain": CFV diff > 0 at >= 2 SE pooled (inverse-variance mean of T=3 and T=4) and positive on both splits.
 - "artefact": LB diff > 0 but CFV diff <= +1 SE (or negative) on both splits.
 - "can't tell": anything else.
No variants beyond these; nothing tuned on the confirm output.
