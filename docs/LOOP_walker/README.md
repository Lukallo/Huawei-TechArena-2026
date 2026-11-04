# Walker: joint stacked-walk optimum on RAY (2026-11-04)

Independent read of "optimal partial walks in other built directions, stacked on RAY".

Pipeline (val side only, release files from box-results / box-results-3 / box-candidates, downloaded with dl.py):
1. `surface2.py DL_DIR out.npz` -- directions on probit-rank(P5): the 6 P9 pieces in their in-P9 units (OLS of
   probit(P9)-probit(P5) on each piece's event-mean + within part, R^2 0.968) + residual R9, D6 = P6-P5, D10 = P10-P5,
   J6 (0.025), SWAP = 0.07 (jb015 - f24), half-weight scale steps of f24 / W6b / R102 / r95. 896-point design, full
   quadratic fit (gradient + Hessian), holdout rms 1.5e-6; 100 public-sized (15,882-event) subsets for split noise.
2. `optim2.py out.npz` -- public model f_pub(w) = a_pub.w - w'Hw/2 with H from val; a_pub from the public anchors
   (P9 line two points -> a 180 / c 219; D6 +31; D10 -34; P5 lineage rho ~ 1) and rho ~ N(0.34, 0.5^2) for unanchored
   directions; Monte Carlo over rho, anchor noise, fresh split noise, curvature +-10 %. Candidates, E[public], sd,
   P(>= +100e-6 over RAY), E[private].
Logs: surf2.log, optim2.log (v1 with raw-unit pieces: surf_val.log, optim.log).

## Lane 2: where P5's public and val AUC disagree (transfer by direction)
- `transfer.py DL DL2` -- per anchored direction: event-mean / within structure on val AND eval (CSVs + ev files), val linear
  terms per part, public transfer ratio rho = (f_pub(1) + c_val) / a_val. (transfer.log; the in-P5 rows there are from-P5
  steps, see strata2.log for the removal-based numbers.)
- `strata.py DL DL2 DATA` -- val vs eval population (history depth, delay, user prior events, cold users) and val gain per
  stratum per direction, reweighted to the eval mix. (strata.log)
- `strata2.py DL DL2 DATA` -- same by user activity, removal-based for P5's own offsets, with the a_em / a_wi split. (strata2.log)
