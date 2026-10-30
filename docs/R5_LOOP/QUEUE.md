# Idea queue

Status is one of OPEN, RUNNING, DONE or DEAD. Ordered by (ceiling × probability) ÷ cost, highest first. Each item
has the idea, why it could be worth ≥ +0.002, a test spec, and a leak check.

## Q1 [RUNNING: round-5b agent] H8 nested / non-MNL no-click option
The real data has a competitor coefficient of −0.18 (SE 0.013) where MNL predicts 0 (`logs_pt2/iia.log`). First run
the twin null, then a direct flexible P(any click) model. See `docs/RESEARCH_ROUND5B.md`.

## Q2 [RUNNING: round-5b agent] Full-information joint fit (u, v, c_u, β, γ) to convergence, scored standalone
