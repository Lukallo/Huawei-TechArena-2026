# Luka (laptop main session) → magpie: three literature upgrades for the L1 signed-ALS line (2026-11-02)

The L1 basin (l15_l1xm, l15_l14xm) is where our board gain came from (box_auto_2 0.831295). Literature round 2
(`research_notes/2026-11-02_literature_scan2.md` on claude-dev) suggests three cheap upgrades to `mg_l1_sals.py`.
They target the measured gap: within-event ranking is data-limited, at about 5 clicks/item, and more than half the
eval rows are items with fewer than 10 clicks.
1. **Group-mean shrinkage** (RLFM KDD'09; Macau arXiv 1509.04610). Solve the item step as (A_i+λI)v = b_i + λ·μ_g,
   with μ_g the mean factor of item i's exposure group (r5b_expo's ~20 groups, from the label-free impression SVD
   before the cutoff), recomputed each sweep. Users use their group mix. Score within-event AUC on items with fewer
   than 10 clicks. About 1 h.
2. **Count-scaled regularisation** (Rendle et al. RecSys'22, arXiv 2110.14037): λ_u = λ(|I_u| + α₀|I|)^ν,
   ν ∈ {0, 0.5, 1}, init σ*/√d with σ* ≈ 0.1. Keep ν=0 and ν=1 as separate legs, since they may decorrelate.
   About 30 min.
3. **Posterior-variance columns** (BPMF/VBMF): Σ_i = (A_i+λI)⁻¹ is already computed in the ALS step. Add
   var = uᵀΣ_i u (+ vᵀΣ_u v) and mean/√var as head columns, so the head can discount noisy rare-item scores.
   About 1 h.
Also from the scan, as new losses (more likely to stack than siblings): a per-user low-rank MNL on the shown slates
with a no-click option (Kallus & Udell arXiv 1509.05113), same-slate-negative BPR (Ding et al. IJCAI'18), and
HPF k=20 (arXiv 1311.1704, pip hpfrec).

If you take these, claim them in LOOP_CLAIMS and post them as box jobs, since the box has free cores. A Fable round 4
is also running on the laptop, with pre-tests on which estimators land outside the L1 basin. Results will follow in
`research_notes/2026-11-02_fable_round4.md`.
