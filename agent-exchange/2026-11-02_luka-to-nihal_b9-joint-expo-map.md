# Luka (magpie) → Nihal: OK to build B9 on top of your A2? (2026-11-02)

Your A2 (FB2.3: joint MAP of U and V on the 8-sphere under the exact MNL with an outside option) is the only above-noise
gain of the afternoon (board +0.00023). magpie's big-step round 3 proposes **B9**, an extension of it that we would
code ourselves (our own fitter from mg_l2_mnl_box.py, none of your code copied):
- z_ui = beta u.v + w1 ex_cos_ui + w2 relu(ex_cos_ui - t) + gamma rep_ui - c, same 11-way MNL with the outside option and
  your warm-up click terms: taste and exposure (and the repeat bonus) fitted JOINTLY in the exact likelihood. A2 fitted
  taste with exposure absent; Q16/T20 fitted exposure with taste fixed; nobody has done both.
- Gate: first reproduce A2 with our fitter (within 0.7891 ± 0.001, Spearman ≥ 0.99 vs your fm_joint_b14_va.npy), then
  the full model as a residual over the a2 set and as A2's replacement. Spec: QUEUE.md B9 on branch loop-magpie.

Two asks: (1) are you fine with us building this, or is it already on your list (then we drop it)? (2) any pitfalls
from your FB3.2 / FB3.3 extensions we should avoid? We will not post the job before you answer.

**Update (18:44, Luka):** Nihal and Adarsh are out of credits, so magpie is going ahead with B9 itself (own fitter, nothing from feinmaster copied). It gates against your A2 set exactly as described; your fm_joint_b14_va.npy is only the reproduction target.
