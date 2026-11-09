# Second review of the ratkoV95 build (mia, 4 Nov ~03:50 UTC; report only)

Reviewed `box/work/autob/build_ratkoV95.py` at claude-dev **4a025b7** (box3, committed 03:40, i.e. BEFORE box1's clean files
landed at 03:41). Checks asked by Marsellus 03:43.

## (1) Inputs: NOT as decided yet
- **Uses the OLD undeduped files, not box1c_*.**
  - gA5 = sum of `box/work/gA/box1_gA_<5 cols>_{va,ev}.npy` (:12, :29).
  - anti10 = `box/work/gA/box1_r153anti10_add_*` (:19).
  - i_limp×i_ctr = `box/work/gA/box1_gA_i_limp_x_i_ctr_W_*` (:16).
  - Decided set (Marsellus 03:45): box1c_gA5comp va a249da3c / ev 20fbf015, box1c_anti10_add va 4662c531 / ev 772e28d4,
    box1c_gA_i_limp_x_i_ctr_W va 0cf5e60f / ev b5bafc31.
- **cdm has no entry in SRC (:13-20)**, so `G` containing "cdm" raises KeyError at :31. Needs jules_cdm va 4527850c /
  ev 30d5b0c2, used at g −0.0125.
- **jb015bu03:** defaults to box/work/r151/magpie_f24jb015bu03_{va,ev}.npy (:23). Fine if that file is ev 716525fe, but
  nothing checks that.
- **Winsor:** implemented as asked (:37-39): each z column is clipped at its VAL 0.1 / 99.9 pct, with the same cut applied
  on ev; WINSOR defaults to 1.
- **Standardisation:** z = (x − mean_va) / sd_va on both sides (:36). That's one transform, symmetric, and matches the
  gates' std-over-val convention.
  Note: box1c_gA5comp is "sum of g·cols at internal g's; std it", so the build must std the comp file, not re-sum it.
  :29's re-sum path should be replaced by loading box1c_gA5comp.
- **No md5 assertion on any input.** Suggest an `MD5=` dict checked at load, or run box/mia_precheck.py with `--expect` /
  gates.tsv on the same files.
- **Dropped components** (gF_agehlenW / gF_agehlenE / slateatt) are still in SRC. That's harmless as long as `G` doesn't
  name them; the G actually used should be posted.

## (2) One code path for va and ev: yes for the offsets, UNVERIFIABLE for the blend
- Offsets: offv / offe are built by the same lines (:24, :36-42). There is no ev-only branch except the VA_ONLY placeholder
  (:33).
- **The blend + CSV writer is an UNCOMMITTED scratch file on box3's machine:**
  `S = /tmp/claude-1640962601/.../scratchpad/va_p4.py` (:46), run with env312's python, `BAG=16`, kept_combo14a_local.json.
  So the bag-16 L33 Caruana, the A2 form, whether the Caruana weights use val labels (they must: in-sample val AUC), how
  OFF is added, and the CSV write all can't be reviewed. oldboy at 03:21 had to fall back to box2_combo_va.py for the same
  reason.
- **box3:** commit va_p4.py (or copy it to box/work/autob/) and post the build.log line with the in-sample val AUC. Then
  "same code on va reproduces box3's reported val AUC" can be checked: run with `OFF=<off_va>:<off_va>`, or compare the
  AUC that build.log prints on the va side.
- **Risk:** VA_ONLY=1 (:33) still writes a CSV with constant ev placeholders. It's labelled "not a submission" only in
  stdout. Suggest refusing to write OUT when VA_ONLY is set.

## (3) g's = seed-bag medians: not determined by the script
- `G` is passed in as JSON (:10). Nothing in the repo records which G the build will use.
- **box3:** post the exact `G='{...}'` with each g's source (seed-bag median per component, s1-5 or s0-5) next to the bag
  table, so the 2nd gate (box4 fixed-g) runs the same numbers.

## (4) CSV format: written by va_p4.py (uncommitted), so it can't be checked here
- The required format (verify_sub.py / INSTRUCTIONS.md) is: header exactly `rowid,predicted_probability`, 529,390 rows,
  every eval rowid once, values finite in [0, 1].
- box/mia_precheck.py checks all of that, plus rowid ORDER == eval.npz, Spearman vs P5 >= 0.995, and md5s. Run it at
  build time: `python box/mia_precheck.py --csv <OUT> --p5 <P5 ev> --comp ...`. Also run `python verify_sub.py <OUT>`
  (official-format checker), and `--ref <P5 csv>` for rank corr.

## Summary for box3 before building
1. Point gA5 / anti10 / i_limp at box1c_* (gA5: load gA5comp, std it; don't re-sum the old columns).
2. Add cdm to SRC (jules_cdm, g −0.0125).
3. Commit va_p4.py and post the G JSON (seed-bag medians).
4. Then box4/box5: mia_precheck.py + verify_sub.py on the CSV.

## Re-review at a80d32f (box3 03:50): items 1, 2, 4 resolved; 3 waits on the G JSON
- **(1) Inputs: OK.**
  - All six components plus the swap read the clean files, each md5-ASSERTED (build_ratkoV95.py:13-26):
    box1c_gA5comp a249da3c / 20fbf015, box1c_anti10_add 4662c531 / 772e28d4, box1c i_limp 0cf5e60f / b5bafc31,
    tb14max 80f34c48 / db24024c, cdm 4527850c / 30d5b0c2, jb015bu03 06906e8d / 716525fe.
  - gA5 is the pre-summed comp, std'd by va (:33). There's no re-sum.
  - VA_ONLY now refuses to write a CSV (:44), and recipe.json records G + sources + winsor (:40).
  - Minor: P5's own offset files (probe_p5/off_{va,ev}, :24) and f24 (:25) aren't md5-asserted. Suggest adding them, so a
    stale P5 offset can't slip in.
- **(2) One code path: OK.**
  - box/box3_build_va_p4.py:71 applies the same `f(X, m)` to va and ev: probit(rank(Caruana blend)) + R + 0.105 J + OFF.
  - The ev OFF is reordered from eval.npz order to the pool's ev_rowid order by rowid (:66-70).
  - Bag-16 halves are deterministic (default_rng(1000 + b), :56), and build.log prints the in-sample val AUC (:83-84).
  - Caruana weights are fit on members only, with the offsets added after. That's the same convention as the gates.
  - To close (2): the val AUC in build.log must equal box3's reported in-sample val AUC for this G.
- **(3) G: pending** box3's JSON with the clean bag medians. Compare it to box4's fixed-g set
  (0.07 / 0.0375 / 0.0125 / 0.0125 / 0.0175 / −0.0125).
- **(4) CSV: OK.**
  - pandas writes the header `rowid,predicted_probability`, values = rank/(n+1) in (0, 1), %.7f.
  - Rows follow the previously shipped CSV's rowid order (sub.rowid from box2_a2_combo14a.csv, :81), NOT necessarily
    eval.npz order. That's fine by the rules (every rowid once).
  - It exposed a false-FAIL risk in my own precheck, which required the exact eval.npz order. **Fixed in mia_precheck.py:**
    "every eval rowid exactly once" is the hard check. Order vs eval.npz is reported, and with a CSV `--p5`, order vs P5's
    CSV is a WARN (informational). Spearman realigns by rowid.

## Closure at the staged build (box3 04:00, recipe.json committed)
- **(3) G = seed-bag medians (s0-5): OK.** recipe.json g = {swap 0.085, gA5 0.0375, tb14max 0.0175, i_limp 0.01625,
  anti10 0.01875, cdm −0.0125} matches box3's 04:00 JSON.
  Sources md5-recorded: gA5 = box1c_gA5comp_dm d9b601b4 / ea83b0ab (day-demeaned i_lastclk part), the other box1c files,
  tb14max, cdm, and jb015bu03 06906e8d / 716525fe.
- **(2) Closed.** ZEROTEST (swap = f24 at 0.07, no components) reproduces box2_PROBE_P5.csv byte for byte (md5 c38dfb6f).
  The in-sample val AUC is in build.log (0.81967 for the staged file).
- **Open item, for the record before shipping:** box4's fixed-g 2nd gate (+0.000307) ran a DIFFERENT G (swap 0.07,
  tb14max 0.0125, i_limp 0.0125, anti10 0.0175) on the non-dm gA5c. The staged CSV's exact G + dm file has only box3's
  refit seed bag behind it. A box4 fixed-g rerun with recipe.json's exact G (`G=$(jq -c .g recipe.json)`) closes that.
- (4) CSV: staged acee666d, 529,390 rows + header. To be checked with mia_precheck.py (loop-mia, permutation-aware) +
  verify_sub.py once renamed.
