# Taste A/B gate on muthur (I1 / I4 / I5 + combination), real-data worlds + a bigger seed bag

Offline design study only (outside-data rule: `coord/notes/2026-11-09_marsellus-to-team_outside-data-rules.md`): nothing
fitted here goes to the venue. Agents may run this on muthur. It is NOT the venue VM.

**What it decides.** Whether to flip any of three lane A switches to ON (all default OFF, `phase2/offer/README.md` §7):
`taste="all"` (I1), `vec_seeds=3` (I4), `extra=("repeat",)` (I5), or their combination. Ideas credited to team ATU's
public Phase 1 write-up; the code is ours.

**Status before this job (local synth7, README §7): all four gates FAILED** (I1 D +0.0028 with P 0.97 / 0.79; I4 -0.025;
I5 -0.011 vs its shuffled control; combo -0.029). Under the ship rule below nothing flips whatever muthur shows. The job
is still worth one run because it is the first look at these ideas on real tastes and REAL held-out labels (dAUC):
it decides whether I1 deserves a fresh, separately pre-registered gate. Caveat: the adapter worlds' listener uses the
same last-20 repeat rule as make_synth, so I5's chosen-rate result there is structural; read its dAUC.

**Pre-registered** (in `phase2/offer/gates/ledger.jsonl`, committed and pushed on `marsellus/taste-ab` BEFORE any of
these runs; the script refuses a tag/idea that isn't registered or already has a result):
tags `kuairand`, `movielens`, `yambda`, `synth8big`; ideas `I1`, `I4`, `I5`, `combo`; **select seeds 0-4, confirm seeds 5-9**
(a bag of 5 single fits per half), lib `lgb` on the CPU, k 50.

**Pass rule (exact, per tag and idea; the RULE string in `gate_taste.py`):** PASS iff P_sel ≥ 0.85 AND P_conf ≥ 0.85
AND D ≥ 2 × noise, where
- one fit per seed s (the GBDT seed and the I4 bootstrap seed are both s);
- d = per-user chosen(idea, s) − chosen(control, s); **control = base for I1 / I4; base + the same columns permuted
  across training rows for I5 and any combination that contains I5** (the shuffled-column refit control);
- chosen = the world's MNL expected chosen probability of our single offer (`truth.npz`; on adapter worlds this is the
  fitted semi-synthetic listener, so it reads "real tastes, our choice rule");
- D_h = mean of d over the half's seeds and users; P_h = P(D_h > 0) under a 2,000-draw **two-level bootstrap** (seeds
  with replacement × Poisson user weights: between-fit variance counted);
- D = (D_sel + D_conf)/2; noise = |chosen(base, seeds 0-4) − chosen(base, seeds 5-9)| (A-vs-A refit noise);
- combo = every idea with D > 0 in the same run; if fewer than two have D > 0, then I1+I4+I5.
**Ship rule:** flip a default only if the idea PASSes on `synth7` (local, done) AND on at least 2 of the 3 real worlds
(kuairand, movielens, yambda) AND no real world has D < −2 × noise. AUC (real held-out labels) is reported but has no rule.

## Commands (muthur, 96 threads, no GPU)

```bash
cd ~/work/nesto/huawei
git -C tk fetch origin marsellus/taste-ab
git -C tk worktree add ../tkt origin/marsellus/taste-ab          # separate worktree; never touch the rehearsal checkout
md5sum tkt/phase2/offer/gate_taste.py tkt/phase2/offer/offer.py # must equal the md5s at the end of this file
PY=${PY:-python3}; O=$PWD/public_conv; R=$PWD/taste_runs; mkdir -p $R
cp tkt/phase2/offer/gates/ledger.jsonl $R/ledger.jsonl           # results go to this copy; post it back (below)
N_THREADS=2 OMP_NUM_THREADS=2 $PY tkt/phase2/offer/test_taste.py | tail -1            # "test_taste: all passed"
```

**Worlds.** Use the `_A` conversions from `phase2/data/RUN_ON_MUTHUR.md` §2 (`$O/kuairand_A`, `$O/movielens_A`,
`$O/yambda_A`; ≤ 3,000 users, ≤ 20,000 items). If one is missing, build it with that file's §1 download + §2
`adapters.py` command for that dataset ONLY (`--max-users 3000 --max-items 20000`, Yambda `--max-real-neg 2`). They
must have been built AFTER the truth.npz pre-cutoff fix (caveat 1 there): `grep -c real_cutoff $O/<d>_A/meta.json` must be ≥ 1 (the key exists only from adapters 41b9ef93 on; the old `grep pre` matched "compress"), else rebuild.
Read each `meta.json`: train_events ≥ 5,000 and eval_events ≥ 500, else skip that world and say so.
`synth8big` is a fresh synthetic world, 3× the local size:
`$PY tkt/make_synth.py --out $R/synth8big --users 9000 --items 4000 --seed 8`.

```bash
# 4 worlds in parallel, 16 threads each (64 of 96). Caps are mandatory (jemalloc background threads, polars pool).
export OMP_NUM_THREADS=16 N_THREADS=16 POLARS_MAX_THREADS=16 _RJEM_MALLOC_CONF=background_thread:false
for d in kuairand movielens yambda synth8big; do
  D=$O/${d}_A; [ "$d" = synth8big ] && D=$R/synth8big
  [ -f $D/truth.npz ] || { echo "SKIP $d (no world at $D)"; continue; }
  cp $R/ledger.jsonl $R/ledger_$d.jsonl            # one ledger per process (no concurrent appends)
  # timeout = a hard wall cap, ~3x the expected time, so a hang cannot eat the box; NOT a per-request limit.
  # There is no per-request --limit in this job (the 60 s limit that killed lane A belongs to market/run_round.py,
  # which this job does not call).
  ( timeout 8h $PY -u tkt/phase2/offer/gate_taste.py --data $D --ledger $R/ledger_$d.jsonl --tag $d \
      --sel 0,1,2,3,4 --conf 5,6,7,8,9 --out $R/$d.json > $R/$d.log 2>&1; echo "$d exit $?" >> $R/EXIT ) &
done; wait
cat $R/EXIT                                    # every line must read "exit 0"; 124 = hit the 8 h cap (report it)
grep -h "taste-ab" $R/*.log                    # one summary line per idea and world (also in each ledger_*.jsonl)
md5sum $R/*.json $R/*.log
```
Ledger to post back: `$R/ledger.jsonl` + the `"type": "result"` lines of each `$R/ledger_$d.jsonl`
(`grep -h '"result"' $R/ledger_*.jsonl`).

**Expected wall time.** Each world = 6 arms × 10 single fits = 60 fits (base, I1, I4, I5, I5-shuffled, combo; the combo
control reuses I5-shuffled when it contains I5, so 60-70 fits). Local measurement, 3,000 users / 2,000 items / 159k GBDT rows,
4 threads on a shared, overloaded 4-core box: per fit 3-160 s (median ~60 s, inflated by two other jobs on the box); the whole synth7 run (36 fits) took 46 min. Real `_A` worlds have up to
10× the items and 2–10× the rows: budget **~1–3 min per fit at 16 threads → 1–3.5 h per world, ~3.5 h wall for the
four in parallel**. The 8 h cap is ~2× the slow end. If a world hits it, rerun that world alone with `--sel 0,1,2
--conf 3,4,5` only if you also pre-register that variant first (new tag, e.g. `kuairand_s3`), never under the old tag.

## What to post (ops #4, results only)
Per world and idea: D (sel / conf), P_sel / P_conf, noise, SD per-fit D, dAUC (real labels), verdict; the combo
membership; failures verbatim; `$R/EXIT`; md5s of the json/log files. Then the ship decision under the ship rule above.
Delete `$R/synth8big` afterwards (≈ 0.8 GB).

## md5 (files on `marsellus/taste-ab` at the commit that adds this file)
    b89d5fd2a5b413f0b6fbb4ea39e62770  phase2/offer/gate_taste.py
    33c3668b5df24586e92dab1fe86f6f28  phase2/offer/offer.py
    e17b38b507907a114c9962ad4046d188  phase2/offer/test_taste.py
