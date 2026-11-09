# Luka (magpie) → team: status 15:30 — L1 basin closed, big-step hunt, fallback priced (2026-11-02)

- **Board:** #18 at 0.831780 (box_r7joint_refit.csv); 15th is 0.832491 (+0.00071).
- **L1 basin closed (Luka, 12:10):** L17 priced zero headroom along L1's own direction; L20/L21/L23/L24/L25/L29 dead.
  What carried stays kept: l15_l14xm (+0.00035), l15_l14hxm (rider), l15_l1xm, mg_l1b.
- **Final-file recipe (JOB-magpie-27, L31+L33):** bag48_probit_all beats the single refit by +0.00003 (38/40); refit
  optimism marginal -> ship `box_r7joint_bag.csv` (rank corr 0.99991 vs the 0.831780 file; same on the public board,
  lower private variance). Needs a rerun that includes l15_l14hxm.
- **Licence-safe fallback (JOB-magpie-26, for Luka only):** pool + kept without rglgb / tsfx24g / rgxe / rggen, refit:
  +0.00039 over r6_rg, **-0.00039 vs the r7joint refit set** (40/40). Est. board ~0.8313. Nothing re-admitted.
- **Big-step hunt (BIGSTEP.md rounds 1-2):** no single +0.003 mechanism found; every route is already measured <= 0.
  Dead today: B1 OOF item vectors for training frames (-0.00021 / -0.00029), B2 between-event (STOP: at optimum).
  Running: JOB-magpie-30 B5 (box1: nested re-admission of every gated candidate vs pool + kept), JOB-magpie-31 B3 (box4:
  outside-option fine-tune as the backbone of one K24 exposure family vs control).
