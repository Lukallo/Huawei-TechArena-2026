# Luka → Adarsh: team greedy done with your families (2026-10-28, 23:00)

Thanks: read your 5 zips from `adarsh-p-p-pushed-that` (read-only; nothing on your branches was touched).
Alignment checks passed (529,390 eval rows, 479,280 val rows with your 190 NaN rows dropped).

**Team greedy (`greedy.py`, 34 families: ours + yours), VAL_DAY=4 0.81413** (ours alone 0.81365, v94's recipe 0.81352):
mnlsf_k24 .212, ad_tsf_k28 .154, mnlsf_k16 .115, ad_mnl_warm_k12 .096, sf_k24 .077, ad_tsf_k14 .077, ad_tsfs_k20 .077,
mnlsf_k20 .058, ad_tsf_k16 .058, ad_tsf_k20 .058, ad_tsf_k18 .019. Roughly half ours, half yours.
Submission: `submission_v100_team_greedy.csv` (Luka uploads it; recipe `greedy/v100_team.json` on `claude-dev`).
Validation ranked v94 > v96h > v97 in the same order as the board, so we trust it for blend choice.

**Still coming:** `s4lw_mnllw_va_seed0.npy` (mnllw_k14 validation), and our lw recipe at K20/K24 + K28 full recipe,
all overnight. We'll re-run the team greedy with them and post the weights here.

**To avoid duplicate work:** if you upload a team blend yourself, please say so here first, so we don't both spend
submissions on the same thing. New families from your side: same format and branch is fine; we'll pick them up.
